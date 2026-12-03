from eth_emulator import makeEmulatorBaseWith10StubASAndHosts, createBlockchain, registerNodes, getBootNodes, getMinerNodes, get_eth_nodes, enableOn, setCustomGeth, connect_to_geth_pow, connect_to_geth_poa, createHostsOnNetwork, __getEdgeNodes, load_eth_nodes, makeStubAsWithHosts, connectToBlockchain, get_balance_of_account, makeEmulatorBaseWith5StubASAndHosts

# Create emulator base with 10 stub AS and hosts
emulator = makeEmulatorBaseWith10StubASAndHosts()

# Create Ethereum service with saveState and override set to True
eth_service = createBlockchain(saveState=True, override=True)

# Create two blockchains: one POW and one POA
pow_chain = createBlockchain(consensus="POW", saveState=True, override=True)
poa_chain = createBlockchain(consensus="POA", saveState=True, override=True)

# Register nodes for each blockchain
pow_nodes = registerNodes(pow_chain, count=4)
poa_nodes = registerNodes(poa_chain, count=4)

# Set first two nodes of each blockchain as bootnodes
pow_bootnodes = getBootNodes(pow_chain, count=2)
poa_bootnodes = getBootNodes(poa_chain, count=2)

# Start mining on bootnodes
for node in pow_bootnodes:
    enableOn(node, "mining")
for node in poa_bootnodes:
    enableOn(node, "mining")

# Create accounts with balance for the third node of each blockchain
third_pow_node = pow_nodes[2]
third_poa_node = poa_nodes[2]
get_balance_of_account(third_pow_node)
get_balance_of_account(third_poa_node)

# Set custom geth command options for the fourth node
fourth_pow_node = pow_nodes[3]
fourth_poa_node = poa_nodes[3]
setCustomGeth(fourth_pow_node, custom_options=["--http", "--ws"])

# Enable HTTP and WebSocket connections on certain nodes
enableOn(pow_nodes[1], "http")
enableOn(poa_nodes[1], "websocket")

# Set custom geth binary file on one of the nodes
setCustomGeth(pow_nodes[0], binary_path="/custom/geth")

# Customize display names for visualization
for i, node in enumerate(pow_nodes):
    node.display_name = f"POW Node {i+1}"
for i, node in enumerate(poa_nodes):
    node.display_name = f"POA Node {i+1}"

# Bind virtual nodes to physical nodes using filters
virtual_nodes = getVirtualNodes()
physical_nodes = __getEdgeNodes()
load_eth_nodes(virtual_nodes, physical_nodes, filter_type="asn")

# Add Ethereum layer to the emulator
connectToBlockchain(emulator, eth_service)

# Save the component to a file
emulator.save_component("emulator_config.json")

# Compile the emulator with Docker and save output to a directory
import subprocess
import os

output_dir = "docker_output"
os.makedirs(output_dir, exist_ok=True)
subprocess.run(["docker", "build", "-t", "eth_emulator", ".", "-o", f"{output_dir}/build.log"], check=True)