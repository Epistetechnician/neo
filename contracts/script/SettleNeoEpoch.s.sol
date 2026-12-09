// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

import {NeoCommonsEscrow} from "../src/NeoCommonsEscrow.sol";

interface Vm {
    function envUint(string calldata) external returns (uint256);
    function envOr(string calldata, uint256) external returns (uint256);
    function envBytes32(string calldata) external returns (bytes32);
    function envAddress(string calldata) external returns (address);
    function startBroadcast(uint256 privateKey) external;
    function stopBroadcast() external;
}

/// @title SettleNeoEpochScript
/// @notice Deploys NeoCommonsEscrow and proposes an offline-verified Neo epoch bundle
///         (e.g., Qwen3-1.7B-Base epoch 101 with 102-bit FRI STARK & T2HashPqai receipt).
///         Works identically on local Anvil (`--rpc-url http://127.0.0.1:8545`) and Base Sepolia
///         (`--rpc-url $BASE_SEPOLIA_RPC_URL --broadcast`).
contract SettleNeoEpochScript {
    Vm internal constant VM = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));

    function run() external returns (address escrowAddr) {
        address governor = VM.envAddress("NEO_GOVERNOR_ADDR");
        uint256 bondWei = VM.envOr("NEO_BOND_WEI", uint256(0.01 ether));
        uint256 poolWei = VM.envOr("NEO_POOL_WEI", uint256(0.1 ether));

        VM.startBroadcast(VM.envUint("NEO_DEPLOYER_KEY"));

        NeoCommonsEscrow escrow = new NeoCommonsEscrow(
            governor,
            uint64(VM.envUint("NEO_CHALLENGE_WINDOW")),
            bondWei,
            bondWei
        );
        escrow.depositBond{value: bondWei}();
        escrow.proposeEpoch{value: poolWei}(
            uint64(VM.envUint("NEO_EPOCH_ID")),
            uint8(VM.envUint("NEO_ASSUMPTION_TIER")),
            VM.envBytes32("NEO_CANDIDATE_ROOT"),
            VM.envBytes32("NEO_LEDGER_HEAD"),
            VM.envBytes32("NEO_ZK_DIGEST"),
            governor
        );

        VM.stopBroadcast();
        return address(escrow);
    }
}
