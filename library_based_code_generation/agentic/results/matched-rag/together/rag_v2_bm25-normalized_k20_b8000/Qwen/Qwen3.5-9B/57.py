from seedemu import *

def main():
    # Create the base emulator
    emu = makeEmulatorBaseWith10StubASAndHosts()

    # Create AS150: 1 Router, 1 Network
    as150 = createNetwork(AS150, NetworkType.STUB)
    as150.addRouter("r1")
    as150.addNetwork("n1", maskNetwork(24))
    emu.addNetwork(as150)

    # Create AS151: 1 Router, 1 Network
    as151 = createNetwork(AS151, NetworkType.STUB)
    as151.addRouter("r1")
    as151.addNetwork("n1", maskNetwork(24))
    emu.addNetwork(as151)

    # Create AS2: 2 Routers, 1 Network
    as2 = createNetwork(AS2, NetworkType.STUB)
    as2.addRouter("r1")
    as2.addRouter("r2")
    as2.addNetwork("n1", maskNetwork(24))
    emu.addNetwork(as2)

    # Create IX 100 and IX 101
    ix100 = createNetwork(IX100, NetworkType.IX)
    ix101 = createNetwork(IX101, NetworkType.IX)

    # Connect AS150 and AS2 via IX 100
    as150.addIxLink("ix100_link", ix100)
    as2.addIxLink("ix100_link", ix100)
    addIxLink(ix100, "as150", "as2")

    # Connect AS151 and AS2 via IX 101
    as151.addIxLink("ix101_link", ix101)
    as2.addIxLink("ix101_link", ix101)
    addIxLink(ix101, "as151", "as2")

    # Create BGP Attacker Component
    attacker = BgpAttackerComponent()
    attacker.addRouter("attacker_r1")
    attacker.addNetwork("attacker_n1", maskNetwork(24))
    emu.addNetwork(attacker)

    # Join Attacker to IX 100
    attacker.addIxLink("ix100_link", ix100)
    addIxLink(ix100, "attacker", "as150")
    addIxLink(ix100, "attacker", "as2")

    # Configure BGP hijacking: Attacker announces AS151's prefix to AS2 via IX 100
    # We assume AS151's network is 10.151.0.0/24
    attacker.addBgpPeer("ix100_as2", as2, "ix100_link", "as2")
    attacker.addBgpPeer("ix100_as150", as150, "ix100_link", "as150")
    
    # Hijack AS151 prefix (10.151.0.0/24) and advertise it to AS2
    attacker.addBgpAnnouncement("10.151.0.0", 24, "as2", "ix100_link")

    # Render the topology
    emu.render()

    # Compile the simulation with Docker
    emu.compile()

if __name__ == "__main__":
    main()