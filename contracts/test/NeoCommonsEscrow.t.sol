// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

import "../src/NeoCommonsEscrow.sol";

interface Vm {
    function warp(uint256) external;
    function prank(address) external;
    function deal(address, uint256) external;
    function expectRevert(bytes4) external;
    function expectRevert(bytes calldata) external;
}

contract NeoCommonsEscrowTest {
    Vm constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));

    NeoCommonsEscrow escrow;
    address governor = address(this);
    address proposer = address(0xA11CE);
    address worker1 = address(0xB0B1);
    address worker2 = address(0xB0B2);
    address challenger = address(0xC4A1);

    receive() external payable {}

    function setUp() public {
        escrow = new NeoCommonsEscrow(governor, 3600, 1 ether, 0.5 ether);
        vm.deal(governor, 100 ether);
        vm.deal(proposer, 10 ether);
        vm.deal(challenger, 10 ether);

        vm.prank(proposer);
        escrow.depositBond{value: 2 ether}();
    }

    function testRejectsT0ClassicalAssumptionTier() public {
        vm.expectRevert(abi.encodeWithSelector(NeoCommonsEscrow.WeakAssumptionTier.selector, uint8(0)));
        escrow.proposeEpoch{value: 1 ether}(
            1,
            0, // T0Classical must fail closed
            keccak256("weights"),
            keccak256("holdout"),
            keccak256("zk"),
            proposer
        );
    }

    function testHappyPathFinalizeConservesBudgetAndPaysWorkers() public {
        escrow.proposeEpoch{value: 10 ether}(
            1,
            2, // T2HashPqai
            keccak256("weights_1"),
            keccak256("holdout_1"),
            keccak256("zk_1"),
            proposer
        );

        // Cannot finalize before challenge deadline
        address[] memory workers = new address[](2);
        workers[0] = worker1;
        workers[1] = worker2;
        uint256[] memory bps = new uint256[](2);
        bps[0] = 6000;
        bps[1] = 4000;

        vm.expectRevert(NeoCommonsEscrow.ChallengeWindowActive.selector);
        escrow.finalizeEpoch(1, workers, bps);

        vm.warp(block.timestamp + 3601);
        escrow.finalizeEpoch(1, workers, bps);

        assert(escrow.pendingWithdrawals(worker1) == 6 ether);
        assert(escrow.pendingWithdrawals(worker2) == 4 ether);

        uint256 balBefore = worker1.balance;
        vm.prank(worker1);
        escrow.withdraw();
        assert(worker1.balance == balBefore + 6 ether);
        assert(escrow.pendingWithdrawals(worker1) == 0);
    }

    function testVerdeLogarithmicBisectionSlashesDishonestProposer() public {
        escrow.proposeEpoch{value: 5 ether}(
            2,
            1,
            keccak256("weights_2"),
            keccak256("holdout_2"),
            keccak256("zk_2"),
            proposer
        );

        // Open 16-step dispute (K = 16 -> exact 4 bisection steps)
        vm.prank(challenger);
        escrow.openDispute{value: 0.5 ether}(2, 16, keccak256("trace_2"));

        // Diverges at step 11: mid=8 (agree), mid=12 (disagree), mid=10 (agree), mid=11 (disagree) -> [10, 11]
        escrow.submitBisectionStep(2, true);  // [8, 16]
        escrow.submitBisectionStep(2, false); // [8, 12]
        escrow.submitBisectionStep(2, true);  // [10, 12]
        escrow.submitBisectionStep(2, false); // [10, 11]

        escrow.resolveDispute(2, true);
        assert(escrow.workerBond(proposer) == 0);
        // Challenger receives bond (0.5 ETH) + slashed proposer bond (2 ETH)
        assert(escrow.pendingWithdrawals(challenger) == 2.5 ether);
        // Governor recovers escrowed pool (5 ETH)
        assert(escrow.pendingWithdrawals(governor) == 5 ether);
    }

    function testFalseChallengeSlashesChallengerAndAllowsFinalization() public {
        escrow.proposeEpoch{value: 4 ether}(
            3,
            2,
            keccak256("weights_3"),
            keccak256("holdout_3"),
            keccak256("zk_3"),
            proposer
        );

        vm.prank(challenger);
        escrow.openDispute{value: 1 ether}(3, 2, keccak256("trace_3"));
        escrow.submitBisectionStep(3, true); // [1, 2]
        escrow.resolveDispute(3, false); // Proposer was honest!

        assert(escrow.pendingWithdrawals(proposer) == 1 ether);
        vm.warp(block.timestamp + 3601);

        address[] memory workers = new address[](1);
        workers[0] = worker1;
        uint256[] memory bps = new uint256[](1);
        bps[0] = 10_000;
        escrow.finalizeEpoch(3, workers, bps);
        assert(escrow.pendingWithdrawals(worker1) == 4 ether);
    }

    function testRejectsOverAllocationBeyond10000Bps() public {
        escrow.proposeEpoch{value: 1 ether}(
            4,
            1,
            keccak256("w4"),
            keccak256("h4"),
            keccak256("z4"),
            proposer
        );
        vm.warp(block.timestamp + 3601);

        address[] memory workers = new address[](2);
        workers[0] = worker1;
        workers[1] = worker2;
        uint256[] memory bps = new uint256[](2);
        bps[0] = 7000;
        bps[1] = 3001; // 10_001 > 10_000 must revert

        vm.expectRevert(NeoCommonsEscrow.InvalidPayoutSchedule.selector);
        escrow.finalizeEpoch(4, workers, bps);
    }

    /// @notice Fuzz test proving strict escrow solvency for any arbitrary pool and 2-worker bps split.
    function testFuzzFinalizeConservesPoolWei(uint96 poolWei, uint16 shareA, uint16 shareB) public {
        uint256 a = uint256(shareA) % 10_001;
        uint256 b = uint256(shareB) % (10_001 - a);
        vm.deal(governor, uint256(poolWei) + 1 ether);

        escrow.proposeEpoch{value: poolWei}(
            99,
            2,
            keccak256("wf"),
            keccak256("hf"),
            keccak256("zf"),
            proposer
        );
        vm.warp(block.timestamp + 3601);

        address[] memory workers = new address[](2);
        workers[0] = worker1;
        workers[1] = worker2;
        uint256[] memory bps = new uint256[](2);
        bps[0] = a;
        bps[1] = b;

        escrow.finalizeEpoch(99, workers, bps);
        uint256 totalAccounted = escrow.pendingWithdrawals(worker1)
            + escrow.pendingWithdrawals(worker2)
            + escrow.pendingWithdrawals(governor);
        assert(totalAccounted == uint256(poolWei));
    }
}
