from seed_emulator import createEmulation, makeEmulatorBaseWith5StubASAndHosts, makeEmulatorBaseWith10StubASAndHosts, createAutonomousSystem, createNetwork, BaseSystem, PoAServer, __configureAutonomousSystem, setBaseSystem, getBaseSystem, getAutonomousSystem, __joinNetwork, joinNetwork, setAutonomousSystem, getRouters, doesAContainB, shouldMerge

def main():
    # Create the emulation instance
    emulator = createEmulation()
    
    # Initialize the base system
    base_system = makeEmulatorBaseWith5StubASAndHosts()
    setBaseSystem(base_system)
    
    # Create the three autonomous systems
    as1 = createAutonomousSystem("AS1")
    as2 = createAutonomousSystem("AS2")
    as3 = createAutonomousSystem("AS3")
    
    # Configure AS1: 5 hosts and 1 router joining a network
    network1 = createNetwork("net1")
    as1_routers = getRouters(as1)
    if len(as1_routers) == 0:
        # If no routers exist, create one for AS1
        router1 = createAutonomousSystem("Router1")
        as1_routers = [router1]
        __configureAutonomousSystem(as1, as1_routers)
    
    # Add hosts to network1
    hosts1 = createHostsOnNetwork(network1, 5)
    # Join network1 to AS1
    __joinNetwork(network1, as1)
    
    # Configure AS2: 3 routers, each joining a different network
    network2 = createNetwork("net2")
    network3 = createNetwork("net3")
    network4 = createNetwork("net4")
    
    routers2 = []
    for i in range(3):
        router = createAutonomousSystem(f"Router2_{i}")
        routers2.append(router)
        __configureAutonomousSystem(as2, routers2)
    
    # Join each router to a different network
    __joinNetwork(network2, routers2[0])
    __joinNetwork(network3, routers2[1])
    __joinNetwork(network4, routers2[2])
    
    # Configure AS3: 2 routers, both joining the same network
    network5 = createNetwork("net5")
    routers3 = []
    for i in range(2):
        router = createAutonomousSystem(f"Router3_{i}")
        routers3.append(router)
        __configureAutonomousSystem(as3, routers3)
    
    # Join both routers to the same network
    __joinNetwork(network5, routers3[0])
    __joinNetwork(network5, routers3[1])
    
    # Set the autonomous systems in the base system
    setAutonomousSystem(as1)
    setAutonomousSystem(as2)
    setAutonomousSystem(as3)
    
    # Create eBGP peering between different autonomous systems
    # Peering between AS1 and AS2
    peering12 = createNetwork("peering12")
    __joinNetwork(peering12, as1)
    __joinNetwork(peering12, as2)
    
    # Peering between AS2 and AS3
    peering23 = createNetwork("peering23")
    __joinNetwork(peering23, as2)
    __joinNetwork(peering23, as3)
    
    # Peering between AS1 and AS3
    peering13 = createNetwork("peering13")
    __joinNetwork(peering13, as1)
    __joinNetwork(peering13, as3)
    
    # Add all layers to the emulator
    emulator.addLayer(base_system)
    emulator.addLayer(as1)
    emulator.addLayer(as2)
    emulator.addLayer(as3)
    
    # Dump the emulator state to a binary file
    emulator.dump("emulation_state.bin")

if __name__ == "__main__":
    main()