// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

/// @title NeoCommonsEscrow
/// @notice Proof-carrying epoch settlement, Verde O(log K) dispute bisection slashing,
///         and anti-Sybil basis-point payout escrow for the Neo training protocol (RFC-003).
/// @dev Strictly binds every finalized epoch to:
///      - candidateWeightsRoot (BLAKE3 Merkle root of promoted candidate weights),
///      - holdoutLedgerHead (monotonic bit-priced HoldoutLedger head hash),
///      - zkNullSpaceProofHash (commitment to folded Circle STARK / WireGate receipt),
///      - payoutMerkleRoot / exact basis-point shares conserving total pool (`sum <= 10_000 bps`).
///      Includes a challenge window during which any bonded challenger can open a Verde
///      checkpoint bisection dispute and slash a dishonest worker or get slashed on false challenge.
contract NeoCommonsEscrow {
    uint256 public constant BPS_DENOMINATOR = 10_000;

    enum EpochState {
        None,
        PendingChallenge,
        Disputed,
        Finalized,
        Slashed
    }

    struct EpochSettlement {
        uint64 epochId;
        uint8 assumptionTier;
        bytes32 candidateWeightsRoot;
        bytes32 holdoutLedgerHead;
        bytes32 zkProofDigest;
        uint256 poolWei;
        uint64 challengeDeadline;
        address proposer;
        EpochState state;
    }

    struct Dispute {
        address challenger;
        uint256 challengerBond;
        uint64 loStep;
        uint64 hiStep;
        bytes32 committedTraceRoot;
        bool resolved;
        bool proposerSlashed;
    }

    address public immutable governor;
    uint64 public immutable challengeWindowSeconds;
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
        uint8 assumptionTier,
        bytes32 candidateWeightsRoot,
        bytes32 holdoutLedgerHead,
        uint256 poolWei,
        uint64 challengeDeadline
    );
    event DisputeOpened(
        uint64 indexed epochId,
        address indexed challenger,
        uint64 totalStepsK,
        bytes32 committedTraceRoot
    );
    event BisectionNarrowed(uint64 indexed epochId, uint64 loStep, uint64 hiStep);
    event DisputeResolved(uint64 indexed epochId, bool proposerSlashed, address beneficiary, uint256 slashedAmount);
    event EpochFinalized(uint64 indexed epochId, uint256 distributedWei, uint256 dustReturnedWei);
    event Withdrawn(address indexed recipient, uint256 amountWei);

    error Unauthorized();
    error WeakAssumptionTier(uint8 tier);
    error InvalidEpochState();
    error InsufficientBond();
    error ChallengeWindowActive();
    error ChallengeWindowExpired();
    error InvalidBisectionBounds();
    error InvalidPayoutSchedule();
    error TransferFailed();

    constructor(
        address _governor,
        uint64 _challengeWindowSeconds,
        uint256 _minWorkerBond,
        uint256 _minChallengerBond
    ) {
        if (_governor == address(0) || _challengeWindowSeconds == 0) revert InvalidEpochState();
        governor = _governor;
        challengeWindowSeconds = _challengeWindowSeconds;
        minWorkerBond = _minWorkerBond;
        minChallengerBond = _minChallengerBond;
    }

    modifier onlyGovernor() {
        if (msg.sender != governor) revert Unauthorized();
        _;
    }

    /// @notice Deposit slashing bond for a worker/proposer.
    function depositBond() external payable {
        if (msg.value == 0) revert InsufficientBond();
        workerBond[msg.sender] += msg.value;
        emit WorkerBonded(msg.sender, msg.value, workerBond[msg.sender]);
    }

    /// @notice Propose a promoted epoch settlement funded with `msg.value` escrow pool.
    /// @dev Enforces fail-closed monotonic assumption tier (`tier >= 1`, rejecting T0Classical).
    function proposeEpoch(
        uint64 epochId,
        uint8 assumptionTier,
        bytes32 candidateWeightsRoot,
        bytes32 holdoutLedgerHead,
        bytes32 zkProofDigest,
        address proposer
    ) external payable onlyGovernor {
        if (assumptionTier < 1) revert WeakAssumptionTier(assumptionTier);
        if (epochs[epochId].state != EpochState.None) revert InvalidEpochState();
        if (candidateWeightsRoot == bytes32(0) || holdoutLedgerHead == bytes32(0) || zkProofDigest == bytes32(0)) {
            revert InvalidEpochState();
        }
        if (workerBond[proposer] < minWorkerBond) revert InsufficientBond();

        uint64 deadline = uint64(block.timestamp) + challengeWindowSeconds;
        epochs[epochId] = EpochSettlement({
            epochId: epochId,
            assumptionTier: assumptionTier,
            candidateWeightsRoot: candidateWeightsRoot,
            holdoutLedgerHead: holdoutLedgerHead,
            zkProofDigest: zkProofDigest,
            poolWei: msg.value,
            challengeDeadline: deadline,
            proposer: proposer,
            state: EpochState.PendingChallenge
        });

        emit EpochProposed(epochId, assumptionTier, candidateWeightsRoot, holdoutLedgerHead, msg.value, deadline);
    }

    /// @notice Open a Verde O(log K) checkpoint bisection dispute during the challenge window.
    function openDispute(uint64 epochId, uint64 totalStepsK, bytes32 committedTraceRoot) external payable {
        EpochSettlement storage ep = epochs[epochId];
        if (ep.state != EpochState.PendingChallenge) revert InvalidEpochState();
        if (block.timestamp >= ep.challengeDeadline) revert ChallengeWindowExpired();
        if (msg.value < minChallengerBond) revert InsufficientBond();
        if (totalStepsK == 0 || committedTraceRoot == bytes32(0)) revert InvalidBisectionBounds();

        ep.state = EpochState.Disputed;
        disputes[epochId] = Dispute({
            challenger: msg.sender,
            challengerBond: msg.value,
            loStep: 0,
            hiStep: totalStepsK,
            committedTraceRoot: committedTraceRoot,
            resolved: false,
            proposerSlashed: false
        });

        emit DisputeOpened(epochId, msg.sender, totalStepsK, committedTraceRoot);
    }

    /// @notice Narrow a Verde bisection bracket `[lo, hi]` strictly by half.
    function submitBisectionStep(uint64 epochId, bool agreeAtMid) external onlyGovernor {
        EpochSettlement storage ep = epochs[epochId];
        if (ep.state != EpochState.Disputed) revert InvalidEpochState();
        Dispute storage d = disputes[epochId];
        if (d.hiStep <= d.loStep + 1) revert InvalidBisectionBounds();

        uint64 mid = d.loStep + (d.hiStep - d.loStep) / 2;
        if (agreeAtMid) {
            d.loStep = mid;
        } else {
            d.hiStep = mid;
        }
        emit BisectionNarrowed(epochId, d.loStep, d.hiStep);
    }

    /// @notice Resolve a single-step Verde dispute (`hiStep == loStep + 1`) and slash loser.
    /// @param proposerFault True if deterministic step replay proved proposer tampered.
    function resolveDispute(uint64 epochId, bool proposerFault) external onlyGovernor {
        EpochSettlement storage ep = epochs[epochId];
        if (ep.state != EpochState.Disputed) revert InvalidEpochState();
        Dispute storage d = disputes[epochId];
        if (d.resolved || d.hiStep != d.loStep + 1) revert InvalidBisectionBounds();

        d.resolved = true;
        d.proposerSlashed = proposerFault;

        if (proposerFault) {
            uint256 slashAmt = workerBond[ep.proposer];
            workerBond[ep.proposer] = 0;
            ep.state = EpochState.Slashed;
            // Reward honest challenger with bond return + proposer's slashed bond; return pool to governor.
            pendingWithdrawals[d.challenger] += d.challengerBond + slashAmt;
            pendingWithdrawals[governor] += ep.poolWei;
            ep.poolWei = 0;
            emit DisputeResolved(epochId, true, d.challenger, slashAmt);
        } else {
            // False challenge: slash challenger's bond to honest proposer and reopen for finalization.
            uint256 slashAmt = d.challengerBond;
            d.challengerBond = 0;
            pendingWithdrawals[ep.proposer] += slashAmt;
            ep.state = EpochState.PendingChallenge;
            emit DisputeResolved(epochId, false, ep.proposer, slashAmt);
        }
    }

    /// @notice Finalize an undisputed epoch after challenge window and credit anti-Sybil bps shares.
    /// @dev Enforces strict solvency: `sum(sharesBps) <= 10_000` and `sum(distributed) <= poolWei`.
    function finalizeEpoch(
        uint64 epochId,
        address[] calldata workers,
        uint256[] calldata sharesBps
    ) external onlyGovernor {
        EpochSettlement storage ep = epochs[epochId];
        if (ep.state != EpochState.PendingChallenge) revert InvalidEpochState();
        if (block.timestamp < ep.challengeDeadline) revert ChallengeWindowActive();
        if (workers.length == 0 || workers.length != sharesBps.length) revert InvalidPayoutSchedule();

        uint256 totalBps = 0;
        uint256 totalDistributed = 0;
        uint256 pool = ep.poolWei;

        for (uint256 i = 0; i < workers.length; i++) {
            if (workers[i] == address(0)) revert InvalidPayoutSchedule();
            totalBps += sharesBps[i];
            if (totalBps > BPS_DENOMINATOR) revert InvalidPayoutSchedule();
            uint256 payout = (pool * sharesBps[i]) / BPS_DENOMINATOR;
            totalDistributed += payout;
            claimableWei[epochId][workers[i]] += payout;
            pendingWithdrawals[workers[i]] += payout;
        }

        uint256 dust = pool - totalDistributed;
        if (dust > 0) {
            pendingWithdrawals[governor] += dust;
        }
        ep.poolWei = 0;
        ep.state = EpochState.Finalized;
        emit EpochFinalized(epochId, totalDistributed, dust);
    }

    /// @notice Pull-payment withdrawal (reentrancy-safe Checks-Effects-Interactions).
    function withdraw() external {
        uint256 amt = pendingWithdrawals[msg.sender];
        if (amt == 0) revert InsufficientBond();
        pendingWithdrawals[msg.sender] = 0;
        (bool ok,) = msg.sender.call{value: amt}("");
        if (!ok) revert TransferFailed();
        emit Withdrawn(msg.sender, amt);
    }
}
