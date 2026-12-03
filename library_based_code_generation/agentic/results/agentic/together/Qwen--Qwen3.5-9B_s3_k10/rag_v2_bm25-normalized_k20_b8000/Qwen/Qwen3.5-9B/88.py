from seedemu import *

def main():
    # Create emulator base with 10 Stub AS and 3 hosts per stub AS
    emu = makeEmulatorBaseWith10StubASAndHosts(3)
    
    # Create Ethereum service layer
    eth = EthereumService()
    
    # Create blockchain with name "pos" and POS consensus
    pos_blockchain = Blockchain("pos", Consensus.POS)
    pos_blockchain.setTerminalTotalDifficulty(30)
    eth.addBlockchain(pos_blockchain)
    
    # Process each host in each AS
    for asn in range(1, 11):
        as_obj = emu.getStubAS(asn)
        for host in as_obj.hosts:
            # Create blockchain virtual node
            v_node = createNode(host, pos_blockchain)
            
            # Create Docker container label
            v_node.setDockerContainerLabel("app", "ethereum-node")
            
            # Enable Geth to communicate via http
            v_node.setBootNodeHttpPort(8545)
            
            # Customize display name
            v_node.displayName = f"Node-{asn}-{host.name}"
            
            # Bind virtual node to physical node
            setVirtualNode(host, v_node)
            
            # Determine node roles based on conditions
            if asn == 1 and host.name == "host1":
                setBeaconSetupNode(v_node)
            elif asn == 2 and host.name == "host2":
                setBootNode(v_node)
            elif asn == 3 and host.name == "host3":
                # Validator node condition
                v_node.setValidator()
            
            # Connect to blockchain
            connectToBlockchain(v_node, pos_blockchain)
    
    # Add Ethereum layer to emulator
    emu.addLayer(eth)
    
    # Render the emulator
    emu.render()
    
    # Compile with Docker with internetMap and etherView enabled
    emu.compile(
        docker=True,
        internetMap=True,
        etherView=True,
        outputDir="./output",
        override=True
    )

if __name__ == "__main__":
    main()