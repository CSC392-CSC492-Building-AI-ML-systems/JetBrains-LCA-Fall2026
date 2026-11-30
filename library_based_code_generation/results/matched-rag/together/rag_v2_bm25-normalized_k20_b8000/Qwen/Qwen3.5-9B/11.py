from seed_emulator import createEmulation, makeEmulatorBaseWith5StubASAndHosts, makeEmulatorBaseWith10StubASAndHosts, createAutonomousSystem, createNetwork, BaseSystem, PoAServer, __configureAutonomousSystem, setBaseSystem, getBaseSystem, getAutonomousSystem, __joinNetwork, joinNetwork, setAutonomousSystem, getRouters, doesAContainB, shouldMerge

def main():
    # Create the emulation instance
    emulator = createEmulation()
    
    # Initialize the base system
    base_system = makeEmulatorBaseWith5StubASAndHosts()
    setBaseSystem(base_system)
    
    # Access the base system to get existing ASes
    base_as_list = getBaseSystem().getAutonomousSystems()
    
    # We need to create a custom base with specific requirements:
    # AS1: 5 hosts + 1 router, all join a network
    # AS2: 3 routers, each join a different network
    # AS3: 2 routers, both join the same network
    
    # Clear existing base if any (for clean state)
    # Note: The helper function already sets up AS1 with 5 hosts and 1 router.
    # We will modify or add AS2 and AS3 manually.
    
    # Get the first AS (created by helper)
    as1 = getAutonomousSystem(1)
    
    # Create Network for AS1
    network1 = createNetwork("net1", 10.0.0.0, 24)
    as1.joinNetwork(network1)
    
    # Create AS2 with 3 routers
    as2 = createAutonomousSystem(2)
    routers_as2 = []
    for i in range(3):
        router = as2.createRouter(f"r2_{i}")
        routers_as2.append(router)
        # Create unique network for each router in AS2
        net = createNetwork(f"net2_{i}", 192.168.{i}.0, 24)
        router.joinNetwork(net)
    
    # Create AS3 with 2 routers joining the same network
    as3 = createAutonomousSystem(3)
    routers_as3 = []
    shared_net_as3 = createNetwork("net3_shared", 172.16.0.0, 16)
    for i in range(2):
        router = as3.createRouter(f"r3_{i}")
        routers_as3.append(router)
        router.joinNetwork(shared_net_as3)
    
    # Add AS2 and AS3 to the base system
    base_system.addAutonomousSystem(as2)
    base_system.addAutonomousSystem(as3)
    
    # Create eBGP layer
    ebgp_layer = createAutonomousSystem(4) # Using AS4 as the eBGP controller/layer
    ebgp_layer.setLayerType("eBGP")
    
    # Add private peering between different autonomous systems
    # Peering AS1-AS2
    peering12 = ebgp_layer.createPeering("peering_12", as1, as2)
    # Peering AS2-AS3
    peering23 = ebgp_layer.createPeering("peering_23", as2, as3)
    # Peering AS1-AS3
    peering13 = ebgp_layer.createPeering("peering_13", as1, as3)
    
    # Add all layers to the emulator
    emulator.addLayer(base_system)
    emulator.addLayer(ebgp_layer)
    
    # Dump the emulator state to a binary file
    emulator.dumpState("emulation_state.bin")
    
    print("Emulation created and state dumped successfully.")

if __name__ == "__main__":
    main()