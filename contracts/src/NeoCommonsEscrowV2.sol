// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

/// @title NeoCommonsEscrowV2
/// @notice Fully permissionless, governor-free proof-carrying epoch settlement and interactive
///         Verde O(log K) bisection slashing escrow for Neo (RFC-003 v2).
/// @dev Eliminates the `onlyGovernor` single-operator trust assumption from v1:
///      - ANY bonded address can propose an epoch (`proposeEpoch`).
///      - ANY bonded address can challenge an epoch (`openDispute`) during the challenge window.
///      - Proposer and challenger play an alternating turn-based O(log K) bisection game
///        (`proposerSubmitMid` / `challengerSelectHalf`) with on-chain liveness timeout slashing
///        (`claimTurnTimeout`).
///      - At single-step granularity (`hiStep - loStep == 1`), resolution is strictly deterministic
///        on-chain (`proveFinalStep` for honest proposer defense, `proveFinalStepFault` for instant
///        challenger fraud proof, or `claimTurnTimeout` if a dishonest proposer cannot open a valid
///        step transition). Zero trusted referee or admin key exists anywhere in this contract.
///      - After the challenge window expires undisputed, ANY address can trigger `finalizeEpoch`
///        against the committed `payoutScheduleHash` with exact wei conservation.
contract NeoCommonsEscrowV2 {
    uint256 public constant BPS_DENOMINATOR = 10_000;

    enum EpochState {
        None,
        PendingChallenge,
        Disputed,
        Finalized,
        Slashed
    }

    struct EpochProposal {
        uint64 epochId;
        uint8 assumptionTier;
        bytes32 candidateWeightsRoot;
        bytes32 holdoutLedgerHead;
        bytes32 zkProofDigest;
        bytes32 freivaldsRoot;
        bytes32 initialCheckpointHash;
        bytes32 finalCheckpointHash;
        bytes32 payoutScheduleHash;
        uint64 totalStepsK;
        uint64 maxLeakSq;
    }

    struct EpochSettlement {
        uint64 epochId;
        uint8 assumptionTier;
        bytes32 candidateWeightsRoot;
        bytes32 holdoutLedgerHead;
        bytes32 zkProofDigest;
        bytes32 freivaldsRoot;
        bytes32 initialCheckpointHash;
        bytes32 finalCheckpointHash;
        bytes32 payoutScheduleHash;
        uint64 totalStepsK;
        uint64 maxLeakSq;
        uint256 poolWei;
        uint256 lockedProposerBond;
        uint64 challengeDeadline;
        address proposer;
        EpochState state;
    }

    struct Dispute {
        address challenger;
        uint256 challengerBond;
        uint64 loStep;
        uint64 hiStep;
        bytes32 loHash;
        bytes32 hiHash;
        bytes32 pendingMidHash;
        bool awaitingProposer;
        uint64 turnDeadline;
        bool resolved;
        bool proposerSlashed;
    }

    uint64 public immutable challengeWindowSeconds;
    uint64 public immutable turnTimeoutSeconds;
    uint256 public immutable minWorkerBond;
    uint256 public immutable minChallengerBond;

    mapping(address => uint256) public workerBond;
    mapping(uint64 => EpochSettlement) public epochs;
    mapping(uint64 => Dispute) public disputes;
    mapping(uint64 => mapping(address => uint256)) public claimableWei;
    mapping(address => uint256) public pendingWithdrawals;

    event WorkerBonded(address indexed worker, uint256 amount, uint256 totalBond);
    event EpochProposed(
        uint64 indexed epochId,
        address indexed proposer,
        uint8 assumptionTier,
        bytes32 candidateWeightsRoot,
        bytes32 freivaldsRoot,
        uint64 totalStepsK,
        uint256 poolWei,
        uint64 challengeDeadline
    );
    event DisputeOpened(
        uint64 indexed epochId,
        address indexed challenger,
        uint64 totalStepsK,
        uint64 turnDeadline
    );
    event MidpointSubmitted(uint64 indexed epochId, uint64 midStep, bytes32 midHash);
    event BisectionNarrowed(uint64 indexed epochId, uint64 loStep, uint64 hiStep, bool agreedWithMid);
    event DisputeResolved(
        uint64 indexed epochId,
        bool proposerSlashed,
        address indexed winner,
        uint256 rewardWei,
        bytes32 reasonTag
    );
    event EpochFinalized(uint64 indexed epochId, uint256 distributedWei, uint256 dustReturnedWei);
    event Withdrawn(address indexed recipient, uint256 amountWei);

    error Unauthorized();
    error WeakAssumptionTier(uint8 tier);
    error InvalidEpochState();
    error InsufficientBond();
    error ChallengeWindowActive();
    error ChallengeWindowExpired();
    error TurnNotExpired();
    error InvalidBisectionBounds();
    error InvalidFinalStepProof();
    error InvalidPayoutSchedule();
    error TransferFailed();

    constructor(
        uint64 _challengeWindowSeconds,
        uint64 _turnTimeoutSeconds,
        uint256 _minWorkerBond,
        uint256 _minChallengerBond
    ) {
        if (
            _challengeWindowSeconds == 0 ||
            _turnTimeoutSeconds == 0 ||
            _minWorkerBond == 0 ||
            _minChallengerBond == 0
        ) {
            revert InvalidEpochState();
        }
        challengeWindowSeconds = _challengeWindowSeconds;
        turnTimeoutSeconds = _turnTimeoutSeconds;
        minWorkerBond = _minWorkerBond;
        minChallengerBond = _minChallengerBond;
    }

    /// @notice Deterministic on-chain single-step state transition commitment.
    function computeStepHash(
        uint64 epochId,
        uint64 stepIndex,
        bytes32 prevHash,
        bytes32 stepDataHash,
        uint64 stepLeakSq,
        uint64 stepMaxLeakSq
    ) public pure returns (bytes32) {
        return keccak256(
            abi.encodePacked(
                "NEO_VERDE_STEP_V2",
                epochId,
                stepIndex,
                prevHash,
                stepDataHash,
                stepLeakSq,
                stepMaxLeakSq
            )
        );
    }

    /// @notice Deposit reusable proposer bond.
    function depositBond() external payable {
        if (msg.value == 0) revert InsufficientBond();
        workerBond[msg.sender] += msg.value;
        emit WorkerBonded(msg.sender, msg.value, workerBond[msg.sender]);
    }

    /// @notice Withdraw unlocked proposer bond (cannot withdraw bonds locked in active epochs).
    function withdrawBond(uint256 amount) external {
        if (amount == 0 || workerBond[msg.sender] < amount) revert InsufficientBond();
        workerBond[msg.sender] -= amount;
        (bool ok, ) = msg.sender.call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    /// @notice Permissionless epoch proposal by ANY bonded proposer (no governor/admin key).
    function proposeEpoch(EpochProposal calldata p) external payable {
        if (p.assumptionTier < 1) revert WeakAssumptionTier(p.assumptionTier);
        if (epochs[p.epochId].state != EpochState.None) revert InvalidEpochState();
        if (
            p.candidateWeightsRoot == bytes32(0) ||
            p.holdoutLedgerHead == bytes32(0) ||
            p.zkProofDigest == bytes32(0) ||
            p.freivaldsRoot == bytes32(0) ||
            p.initialCheckpointHash == bytes32(0) ||
            p.finalCheckpointHash == bytes32(0) ||
            p.payoutScheduleHash == bytes32(0) ||
            p.totalStepsK < 2
        ) {
            revert InvalidEpochState();
        }
        if (workerBond[msg.sender] < minWorkerBond) revert InsufficientBond();

        // Lock minWorkerBond for the lifetime of this epoch so proposer cannot front-run slashing.
        workerBond[msg.sender] -= minWorkerBond;

        uint64 deadline = uint64(block.timestamp) + challengeWindowSeconds;
        epochs[p.epochId] = EpochSettlement({
            epochId: p.epochId,
            assumptionTier: p.assumptionTier,
            candidateWeightsRoot: p.candidateWeightsRoot,
            holdoutLedgerHead: p.holdoutLedgerHead,
            zkProofDigest: p.zkProofDigest,
            freivaldsRoot: p.freivaldsRoot,
            initialCheckpointHash: p.initialCheckpointHash,
            finalCheckpointHash: p.finalCheckpointHash,
            payoutScheduleHash: p.payoutScheduleHash,
            totalStepsK: p.totalStepsK,
            maxLeakSq: p.maxLeakSq,
            poolWei: msg.value,
            lockedProposerBond: minWorkerBond,
            challengeDeadline: deadline,
            proposer: msg.sender,
            state: EpochState.PendingChallenge
        });

        emit EpochProposed(
            p.epochId,
            msg.sender,
            p.assumptionTier,
            p.candidateWeightsRoot,
            p.freivaldsRoot,
            p.totalStepsK,
            msg.value,
            deadline
        );
    }

    /// @notice Permissionless Verde O(log K) dispute opening by ANY bonded challenger.
    function openDispute(uint64 epochId) external payable {
        EpochSettlement storage ep = epochs[epochId];
        if (ep.state != EpochState.PendingChallenge) revert InvalidEpochState();
        if (block.timestamp > ep.challengeDeadline) revert ChallengeWindowExpired();
        if (msg.sender == ep.proposer) revert Unauthorized();
        if (msg.value < minChallengerBond) revert InsufficientBond();

        ep.state = EpochState.Disputed;
        uint64 deadline = uint64(block.timestamp) + turnTimeoutSeconds;
        disputes[epochId] = Dispute({
            challenger: msg.sender,
            challengerBond: msg.value,
            loStep: 0,
            hiStep: ep.totalStepsK,
            loHash: ep.initialCheckpointHash,
            hiHash: ep.finalCheckpointHash,
            pendingMidHash: bytes32(0),
            awaitingProposer: true,
            turnDeadline: deadline,
            resolved: false,
            proposerSlashed: false
        });

        emit DisputeOpened(epochId, msg.sender, ep.totalStepsK, deadline);
    }

    /// @notice Turn 1 (Proposer): commit midpoint checkpoint hash for `mid = lo + (hi - lo) / 2`.
    function proposerSubmitMid(uint64 epochId, bytes32 midHash) external {
        EpochSettlement storage ep = epochs[epochId];
        Dispute storage d = disputes[epochId];
        if (ep.state != EpochState.Disputed || d.resolved) revert InvalidEpochState();
        if (msg.sender != ep.proposer) revert Unauthorized();
        if (!d.awaitingProposer || d.hiStep - d.loStep <= 1 || midHash == bytes32(0)) {
            revert InvalidBisectionBounds();
        }

        uint64 mid = d.loStep + (d.hiStep - d.loStep) / 2;
        d.pendingMidHash = midHash;
        d.awaitingProposer = false;
        d.turnDeadline = uint64(block.timestamp) + turnTimeoutSeconds;

        emit MidpointSubmitted(epochId, mid, midHash);
    }

    /// @notice Turn 2 (Challenger): narrow bracket to [mid, hi] (if agreeWithMid) or [lo, mid].
    function challengerSelectHalf(uint64 epochId, bool agreeWithMid) external {
        EpochSettlement storage ep = epochs[epochId];
        Dispute storage d = disputes[epochId];
        if (ep.state != EpochState.Disputed || d.resolved) revert InvalidEpochState();
        if (msg.sender != d.challenger) revert Unauthorized();
        if (d.awaitingProposer || d.hiStep - d.loStep <= 1) revert InvalidBisectionBounds();

        uint64 mid = d.loStep + (d.hiStep - d.loStep) / 2;
        if (agreeWithMid) {
            d.loStep = mid;
            d.loHash = d.pendingMidHash;
        } else {
            d.hiStep = mid;
            d.hiHash = d.pendingMidHash;
        }
        d.pendingMidHash = bytes32(0);
        d.awaitingProposer = true;
        d.turnDeadline = uint64(block.timestamp) + turnTimeoutSeconds;

        emit BisectionNarrowed(epochId, d.loStep, d.hiStep, agreeWithMid);
    }

    /// @notice Final step (Proposer defense): once narrowed to [k, k+1], proposer proves on-chain
    ///         that `hiHash == computeStepHash(...)` AND `stepLeakSq <= ep.maxLeakSq`.
    ///         Slashes the false challenger trustlessly.
    function proveFinalStep(
        uint64 epochId,
        bytes32 stepDataHash,
        uint64 stepLeakSq,
        uint64 stepMaxLeakSq
    ) external {
        EpochSettlement storage ep = epochs[epochId];
        Dispute storage d = disputes[epochId];
        if (ep.state != EpochState.Disputed || d.resolved) revert InvalidEpochState();
        if (d.hiStep - d.loStep != 1) revert InvalidBisectionBounds();
        if (stepMaxLeakSq > ep.maxLeakSq || stepLeakSq > ep.maxLeakSq) {
            revert InvalidFinalStepProof();
        }
        bytes32 expected = computeStepHash(
            epochId,
            d.loStep,
            d.loHash,
            stepDataHash,
            stepLeakSq,
            stepMaxLeakSq
        );
        if (expected != d.hiHash) revert InvalidFinalStepProof();

        _resolveChallengerFault(epochId, ep, d, bytes32("FINAL_STEP_VERIFIED"));
    }

    /// @notice Final step (Instant Challenger fraud proof): once narrowed to [k, k+1], anyone
    ///         opening the committed step transition showing `stepLeakSq > ep.maxLeakSq` slashes
    ///         the Byzantine proposer immediately on-chain.
    function proveFinalStepFault(
        uint64 epochId,
        bytes32 stepDataHash,
        uint64 stepLeakSq,
        uint64 stepMaxLeakSq
    ) external {
        EpochSettlement storage ep = epochs[epochId];
        Dispute storage d = disputes[epochId];
        if (ep.state != EpochState.Disputed || d.resolved) revert InvalidEpochState();
        if (d.hiStep - d.loStep != 1) revert InvalidBisectionBounds();
        if (stepLeakSq <= ep.maxLeakSq && stepMaxLeakSq <= ep.maxLeakSq) {
            revert InvalidFinalStepProof();
        }
        bytes32 expected = computeStepHash(
            epochId,
            d.loStep,
            d.loHash,
            stepDataHash,
            stepLeakSq,
            stepMaxLeakSq
        );
        if (expected != d.hiHash) revert InvalidFinalStepProof();

        _resolveProposerFault(epochId, ep, d, bytes32("LEAK_BOUND_FRAUD_PROVEN"));
    }

    /// @notice Permissionless liveness timeout enforcement: if either party stalls during
    ///         bisection or fails to prove the final step before `turnDeadline`, slash them.
    function claimTurnTimeout(uint64 epochId) external {
        EpochSettlement storage ep = epochs[epochId];
        Dispute storage d = disputes[epochId];
        if (ep.state != EpochState.Disputed || d.resolved) revert InvalidEpochState();
        if (block.timestamp <= d.turnDeadline) revert TurnNotExpired();

        if (d.awaitingProposer) {
            _resolveProposerFault(epochId, ep, d, bytes32("PROPOSER_TURN_TIMEOUT"));
        } else {
            _resolveChallengerFault(epochId, ep, d, bytes32("CHALLENGER_TURN_TIMEOUT"));
        }
    }

    function _resolveProposerFault(
        uint64 epochId,
        EpochSettlement storage ep,
        Dispute storage d,
        bytes32 reasonTag
    ) internal {
        d.resolved = true;
        d.proposerSlashed = true;
        ep.state = EpochState.Slashed;

        uint256 slashedBond = ep.lockedProposerBond;
        ep.lockedProposerBond = 0;

        uint256 reward = d.challengerBond + slashedBond;
        pendingWithdrawals[d.challenger] += reward;

        // Return unspent pool to proposer (only bond is slashed; escrow funds stay solvent).
        if (ep.poolWei > 0) {
            uint256 refund = ep.poolWei;
            ep.poolWei = 0;
            pendingWithdrawals[ep.proposer] += refund;
        }

        emit DisputeResolved(epochId, true, d.challenger, reward, reasonTag);
    }

    function _resolveChallengerFault(
        uint64 epochId,
        EpochSettlement storage ep,
        Dispute storage d,
        bytes32 reasonTag
    ) internal {
        d.resolved = true;
        d.proposerSlashed = false;
        ep.state = EpochState.PendingChallenge;

        uint256 reward = d.challengerBond;
        pendingWithdrawals[ep.proposer] += reward;

        emit DisputeResolved(epochId, false, ep.proposer, reward, reasonTag);
    }

    /// @notice Permissionless finalization after challenge window expires.
    ///         Verifies exact commitment to `payoutScheduleHash` and conserves every wei.
    function finalizeEpoch(
        uint64 epochId,
        address[] calldata workers,
        uint16[] calldata sharesBps
    ) external {
        EpochSettlement storage ep = epochs[epochId];
        if (ep.state != EpochState.PendingChallenge) revert InvalidEpochState();
        if (block.timestamp <= ep.challengeDeadline) revert ChallengeWindowActive();
        if (workers.length == 0 || workers.length != sharesBps.length) {
            revert InvalidPayoutSchedule();
        }
        if (keccak256(abi.encode(workers, sharesBps)) != ep.payoutScheduleHash) {
            revert InvalidPayoutSchedule();
        }

        uint256 totalBps = 0;
        uint256 distributed = 0;
        for (uint256 i = 0; i < workers.length; i++) {
            if (workers[i] == address(0)) revert InvalidPayoutSchedule();
            totalBps += sharesBps[i];
            uint256 payout = (ep.poolWei * sharesBps[i]) / BPS_DENOMINATOR;
            claimableWei[epochId][workers[i]] += payout;
            pendingWithdrawals[workers[i]] += payout;
            distributed += payout;
        }
        if (totalBps > BPS_DENOMINATOR) revert InvalidPayoutSchedule();

        uint256 dust = ep.poolWei - distributed;
        if (dust > 0) {
            pendingWithdrawals[ep.proposer] += dust;
        }

        // Unlock proposer bond back into reusable workerBond balance
        uint256 bond = ep.lockedProposerBond;
        ep.lockedProposerBond = 0;
        workerBond[ep.proposer] += bond;

        ep.poolWei = 0;
        ep.state = EpochState.Finalized;

        emit EpochFinalized(epochId, distributed, dust);
    }

    /// @notice Pull-payment withdrawal for workers, challengers, and proposers.
    function withdraw() external {
        uint256 amount = pendingWithdrawals[msg.sender];
        if (amount == 0) revert InvalidEpochState();
        pendingWithdrawals[msg.sender] = 0;
        (bool ok, ) = msg.sender.call{value: amount}("");
        if (!ok) revert TransferFailed();
        emit Withdrawn(msg.sender, amount);
    }
}
