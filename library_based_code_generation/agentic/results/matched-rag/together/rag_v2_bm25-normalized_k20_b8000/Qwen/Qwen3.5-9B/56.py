from seed_emulator import createEmulation, joinNetwork, joinInternetExchange, PoAServer

def main():
    # Create the emulation environment
    emulation = createEmulation()
    
    # Define ASNs
    AS150 = 150
    AS151 = 151
    AS152 = 152
    
    # Create AS150 (Transit AS) with 4 routers and 3 networks
    # We manually add routers and networks to AS150
    routers_150 = []
    networks_150 = []
    
    # Add 4 routers to AS150
    for i in range(4):
        router = emulation.addRouter(f"R150_{i}", AS150)
        routers_150.append(router)
    
    # Add 3 networks to AS150
    for i in range(3):
        network = emulation.addNetwork(f"Net150_{i}", AS150)
        networks_150.append(network)
        
    # Connect routers to networks in AS150
    for i, router in enumerate(routers_150):
        if i < len(networks_150):
            router.joinNetwork(networks_150[i])
            
    # Create AS151 with a web host and a router
    router_151 = emulation.addRouter("R151", AS151)
    host_151 = emulation.addHost("WebHost151", AS151)
    network_151 = emulation.addNetwork("Net151", AS151)
    
    router_151.joinNetwork(network_151)
    host_151.joinNetwork(network_151)
    
    # Create AS152 with a web host and a router
    router_152 = emulation.addRouter("R152", AS152)
    host_152 = emulation.addHost("WebHost152", AS152)
    network_152 = emulation.addNetwork("Net152", AS152)
    
    router_152.joinNetwork(network_152)
    host_152.joinNetwork(network_152)
    
    # Join AS151 and AS152 to a network (assuming they join their own networks as per instruction)
    # The instruction says "they should each join a network", which we did above.
    
    # Join AS151 and AS152 to an Internet Exchange
    ix = emulation.addInternetExchange("IX1")
    router_151.joinInternetExchange(ix)
    router_152.joinInternetExchange(ix)
    
    # Set up BGP peering between AS150 and AS151
    # We need to find routers in AS150 and AS151 to establish peering
    # Assuming the first router in each AS will peer
    router_150_first = routers_150[0]
    router_151_first = router_151
    
    # Establish BGP session between AS150 and AS151
    router_150_first.addBgpPeer(router_151_first, 151)
    
    # Set up BGP peering between AS150 and AS152
    router_150_second = routers_150[1]
    router_152_first = router_152
    
    # Establish BGP session between AS150 and AS152
    router_150_second.addBgpPeer(router_152_first, 152)
    
    # Add all layers to the emulator (this is implicit in the creation process)
    # The emulation object now contains all the configured ASes, routers, hosts, and networks
    
    # Dump the emulator's state to a binary file
    emulation.dumpState("emulation_state.bin")
    
    print("Emulation setup complete and state dumped to emulation_state.bin")

if __name__ == "__main__":
    main()