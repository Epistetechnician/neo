// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

import {NeoCommonsEscrowV2} from "../src/NeoCommonsEscrowV2.sol";

interface VmV2 {
    function warp(uint256) external;
    function prank(address) external;
    function deal(address, uint256) external;
    function expectRevert(bytes4) external;
    function expectRevert(bytes calldata) external;
    function assume(bool) external;
}

contract NeoCommonsEscrowV2Test {
    VmV2 internal constant vm = VmV2(address(uint160(uint256(keccak256("hevm cheat code")))));
    NeoCommonsEscrowV2 internal escrow;

    address internal proposer = address(0xA11CE);
    address internal challenger = address(0xB0B);
    address internal anyone = address(0xCAFE);
    address internal workerA = address(0x1111);
    address internal workerB = address(0x2222);

    uint64 internal constant CHALLENGE_WINDOW = 60;
    uint64 internal constant TURN_TIMEOUT = 30;
    uint256 internal constant MIN_BOND = 0.01 ether;

    function assertEq(uint256 a, uint256 b) internal pure {
        require(a == b, "assertEq uint256 failed");
    }

    function setUp() public {
        escrow = new NeoCommonsEscrowV2(CHALLENGE_WINDOW, TURN_TIMEOUT, MIN_BOND, MIN_BOND);
        vm.deal(proposer, 10 ether);
        vm.deal(challenger, 10 ether);
        vm.deal(anyone, 1 ether);
        vm.prank(proposer);
        escrow.depositBond{value: 0.1 ether}();
    }

    function _mkProposal(
        uint64 epochId,
        uint8 tier,
        bytes32 c0,
        bytes32 cK,
        bytes32 payoutHash,
        uint64 stepsK,
        uint64 maxLeak
    ) internal pure returns (NeoCommonsEscrowV2.EpochProposal memory) {
        return NeoCommonsEscrowV2.EpochProposal({
            epochId: epochId,
            assumptionTier: tier,
            candidateWeightsRoot: keccak256(abi.encodePacked("w", epochId)),
            holdoutLedgerHead: keccak256(abi.encodePacked("h", epochId)),
            zkProofDigest: keccak256(abi.encodePacked("zk", epochId)),
            freivaldsRoot: keccak256(abi.encodePacked("fr", epochId)),
            initialCheckpointHash: c0,
            finalCheckpointHash: cK,
            payoutScheduleHash: payoutHash,
            totalStepsK: stepsK,
            maxLeakSq: maxLeak
        });
    }

    function _buildTrace(
        uint64 epochId,
        uint64 stepsK,
        uint64 faultStep,
        uint64 faultLeakSq,
        uint64 maxLeakSq
    ) internal view returns (bytes32[] memory hashes, bytes32[] memory dataHashes, uint64[] memory leaks) {
        hashes = new bytes32[](stepsK + 1);
        dataHashes = new bytes32[](stepsK);
        leaks = new uint64[](stepsK);
        hashes[0] = keccak256(abi.encodePacked("GENESIS", epochId));
        for (uint64 s = 0; s < stepsK; s++) {
            dataHashes[s] = keccak256(abi.encodePacked("STEP_DATA", epochId, s));
            leaks[s] = (s == faultStep) ? faultLeakSq : 0;
            hashes[s + 1] = escrow.computeStepHash(
                epochId,
                s,
                hashes[s],
                dataHashes[s],
                leaks[s],
                maxLeakSq
            );
        }
    }

    function test_rejectsWeakT0AssumptionTier() public {
        address[] memory workers = new address[](1);
        workers[0] = workerA;
        uint16[] memory bps = new uint16[](1);
        bps[0] = 10_000;

        NeoCommonsEscrowV2.EpochProposal memory p =
            _mkProposal(1, 0, keccak256("c0"), keccak256("cK"), keccak256(abi.encode(workers, bps)), 8, 100);
        vm.prank(proposer);
        vm.expectRevert(abi.encodeWithSelector(NeoCommonsEscrowV2.WeakAssumptionTier.selector, uint8(0)));
        escrow.proposeEpoch{value: 0.1 ether}(p);
    }

    function test_permissionlessProposeAndAnyoneFinalizesWithExactConservation() public {
        address[] memory workers = new address[](2);
        workers[0] = workerA;
        workers[1] = workerB;
        uint16[] memory bps = new uint16[](2);
        bps[0] = 6000;
        bps[1] = 4000;

        uint256 bondBefore = escrow.workerBond(proposer);
        vm.prank(proposer);
        escrow.proposeEpoch{value: 1 ether}(
            _mkProposal(10, 2, keccak256("c0"), keccak256("c8"), keccak256(abi.encode(workers, bps)), 8, 100)
        );
        assertEq(escrow.workerBond(proposer), bondBefore - MIN_BOND);

        uint16[] memory badBps = new uint16[](2);
        badBps[0] = 9000;
        badBps[1] = 1000;
        vm.warp(block.timestamp + CHALLENGE_WINDOW + 1);
        vm.prank(anyone);
        vm.expectRevert(NeoCommonsEscrowV2.InvalidPayoutSchedule.selector);
        escrow.finalizeEpoch(10, workers, badBps);

        vm.prank(anyone);
        escrow.finalizeEpoch(10, workers, bps);

        assertEq(escrow.pendingWithdrawals(workerA), 0.6 ether);
        assertEq(escrow.pendingWithdrawals(workerB), 0.4 ether);
        assertEq(escrow.workerBond(proposer), bondBefore);

        vm.prank(workerA);
        escrow.withdraw();
        assertEq(workerA.balance, 0.6 ether);
    }

    function test_permissionlessInteractiveBisectionSlashesByzantineProposerOnFraudProof() public {
        uint64 epochId = 20;
        uint64 stepsK = 8;
        uint64 faultStep = 5;
        uint64 maxLeak = 100;
        (bytes32[] memory hashes, bytes32[] memory dataHashes, uint64[] memory leaks) =
            _buildTrace(epochId, stepsK, faultStep, 9999, maxLeak);

        address[] memory workers = new address[](1);
        workers[0] = workerA;
        uint16[] memory bps = new uint16[](1);
        bps[0] = 10_000;

        vm.prank(proposer);
        escrow.proposeEpoch{value: 0.5 ether}(
            _mkProposal(epochId, 2, hashes[0], hashes[stepsK], keccak256(abi.encode(workers, bps)), stepsK, maxLeak)
        );

        vm.prank(challenger);
        escrow.openDispute{value: MIN_BOND}(epochId);

        // O(log 8) = 3 alternating interactive rounds: [0,8]->[4,8]->[4,6]->[5,6]
        vm.prank(proposer);
        escrow.proposerSubmitMid(epochId, hashes[4]);
        vm.prank(challenger);
        escrow.challengerSelectHalf(epochId, true);

        vm.prank(proposer);
        escrow.proposerSubmitMid(epochId, hashes[6]);
        vm.prank(challenger);
        escrow.challengerSelectHalf(epochId, false);

        vm.prank(proposer);
        escrow.proposerSubmitMid(epochId, hashes[5]);
        vm.prank(challenger);
        escrow.challengerSelectHalf(epochId, true);

        vm.prank(challenger);
        escrow.proveFinalStepFault(epochId, dataHashes[5], leaks[5], maxLeak);

        assertEq(escrow.pendingWithdrawals(challenger), 2 * MIN_BOND);
        assertEq(escrow.pendingWithdrawals(proposer), 0.5 ether);
        (, , , , , , , , , , , , , , , NeoCommonsEscrowV2.EpochState st) = escrow.epochs(epochId);
        assertEq(uint8(st), uint8(NeoCommonsEscrowV2.EpochState.Slashed));
    }

    function test_honestProposerDefendsAgainstFalseChallengerAndSlashesChallenger() public {
        uint64 epochId = 30;
        uint64 stepsK = 4;
        uint64 maxLeak = 100;
        (bytes32[] memory hashes, bytes32[] memory dataHashes, uint64[] memory leaks) =
            _buildTrace(epochId, stepsK, 999, 0, maxLeak);

        address[] memory workers = new address[](1);
        workers[0] = workerA;
        uint16[] memory bps = new uint16[](1);
        bps[0] = 10_000;

        vm.prank(proposer);
        escrow.proposeEpoch{value: 0.2 ether}(
            _mkProposal(epochId, 2, hashes[0], hashes[stepsK], keccak256(abi.encode(workers, bps)), stepsK, maxLeak)
        );

        vm.prank(challenger);
        escrow.openDispute{value: MIN_BOND}(epochId);

        vm.prank(proposer);
        escrow.proposerSubmitMid(epochId, hashes[2]);
        vm.prank(challenger);
        escrow.challengerSelectHalf(epochId, false);

        vm.prank(proposer);
        escrow.proposerSubmitMid(epochId, hashes[1]);
        vm.prank(challenger);
        escrow.challengerSelectHalf(epochId, false);

        vm.prank(proposer);
        escrow.proveFinalStep(epochId, dataHashes[0], leaks[0], maxLeak);

        assertEq(escrow.pendingWithdrawals(proposer), MIN_BOND);
        assertEq(escrow.pendingWithdrawals(challenger), 0);
        (, , , , , , , , , , , , , , , NeoCommonsEscrowV2.EpochState st) = escrow.epochs(epochId);
        assertEq(uint8(st), uint8(NeoCommonsEscrowV2.EpochState.PendingChallenge));
    }

    function test_turnTimeoutSlashesStallingProposerTrustlessly() public {
        uint64 epochId = 40;
        address[] memory workers = new address[](1);
        workers[0] = workerA;
        uint16[] memory bps = new uint16[](1);
        bps[0] = 10_000;

        vm.prank(proposer);
        escrow.proposeEpoch{value: 0.3 ether}(
            _mkProposal(epochId, 2, keccak256("c0"), keccak256("forged_c8"), keccak256(abi.encode(workers, bps)), 8, 100)
        );

        vm.prank(challenger);
        escrow.openDispute{value: MIN_BOND}(epochId);

        vm.warp(block.timestamp + TURN_TIMEOUT + 1);
        vm.prank(anyone);
        escrow.claimTurnTimeout(epochId);

        assertEq(escrow.pendingWithdrawals(challenger), 2 * MIN_BOND);
        (, , , , , , , , , , , , , , , NeoCommonsEscrowV2.EpochState st) = escrow.epochs(epochId);
        assertEq(uint8(st), uint8(NeoCommonsEscrowV2.EpochState.Slashed));
    }

    function testFuzz_permissionlessPayoutConservation(uint96 poolWei, uint16 bpsA, uint16 bpsB) public {
        vm.assume(poolWei > 0 && poolWei <= 5 ether);
        uint256 sumBps = uint256(bpsA) + uint256(bpsB);
        vm.assume(sumBps <= 10_000);

        address[] memory workers = new address[](2);
        workers[0] = workerA;
        workers[1] = workerB;
        uint16[] memory bps = new uint16[](2);
        bps[0] = bpsA;
        bps[1] = bpsB;

        vm.prank(proposer);
        escrow.proposeEpoch{value: poolWei}(
            _mkProposal(99, 2, keccak256("c0"), keccak256("c8"), keccak256(abi.encode(workers, bps)), 8, 100)
        );

        vm.warp(block.timestamp + CHALLENGE_WINDOW + 1);
        vm.prank(anyone);
        escrow.finalizeEpoch(99, workers, bps);

        uint256 totalOut = escrow.pendingWithdrawals(workerA) +
            escrow.pendingWithdrawals(workerB) +
            escrow.pendingWithdrawals(proposer);
        assertEq(totalOut, poolWei);
    }
}
