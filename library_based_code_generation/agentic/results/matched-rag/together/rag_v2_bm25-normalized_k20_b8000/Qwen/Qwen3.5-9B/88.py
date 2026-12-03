from seedemu import *

# Create the emulator base with 10 Stub AS and 3 hosts per stub AS
emulator = makeEmulatorBaseWith10StubASAndHosts(3)

# Create the Ethereum service layer
eth = EthereumService()

# Create the blockchain with name "pos" and POS consensus
blockchain = Blockchain("pos", Consensus.POS)
blockchain.setTerminalTotalDifficulty(30)

# Add the blockchain to the Ethereum service
eth.addBlockchain(blockchain)

# Add the Ethereum service to the emulator
emulator.addService(eth)

# Helper function to get a host from a specific AS
def get_host(asn, hostname):
    return getNodeByAsnAndName(asn, hostname)

# Iterate through all ASes and their hosts to configure nodes
for asn in range(1, 11):
    as_obj = emulator.getStubAS(asn)
    for i in range(3):
        host = get_host(asn, f"host{asn}{i}")
        
        # Create a virtual node for this host
        vnode = createNode(host)
        
        # Set Docker container label
        vnode.setDockerContainerLabel("app", "ethereum-node")
        
        # Enable Geth to communicate via HTTP
        vnode.setBootNodeHttpPort(8545)
        
        # Bind virtual node to physical node
        setVirtualNode(host, vnode)
        
        # Customize display names
        vnode.setDisplayName(f"Node-{asn}-{i}")
        
        # Determine node roles based on conditions
        if asn == 1 and i == 0:
            # First host of first AS as BeaconSetupNode
            setBeaconSetupNode(vnode)
        elif asn == 1 and i == 1:
            # Second host of first AS as BootNode
            setBootNode(vnode)
        elif asn == 1 and i == 2:
            # Third host of first AS as Validator
            connectToBlockchain(vnode, blockchain)
        elif asn == 2 and i == 0:
            # First host of second AS as BootNode
            setBootNode(vnode)
        elif asn == 2 and i == 1:
            # Second host of second AS as Validator
            connectToBlockchain(vnode, blockchain)
        elif asn == 2 and i == 2:
            # Third host of second AS as Validator
            connectToBlockchain(vnode, blockchain)
        elif asn == 3 and i == 0:
            # First host of third AS as BeaconSetupNode
            setBeaconSetupNode(vnode)
        elif asn == 3 and i == 1:
            # Second host of third AS as BootNode
            setBootNode(vnode)
        elif asn == 3 and i == 2:
            # Third host of third AS as Validator
            connectToBlockchain(vnode, blockchain)
        else:
            # Default: Validator nodes for remaining hosts
            connectToBlockchain(vnode, blockchain)

# Compile the emulator with Docker
output_dir = "./output"
emulator.compile(output_dir, internetMap=True, etherView=True, override=True)