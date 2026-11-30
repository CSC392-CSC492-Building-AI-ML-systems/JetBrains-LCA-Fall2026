from seedemu import *

def main():
    # Create the base emulator
    emu = makeEmulatorBaseWith10StubASAndHosts()

    # Create Autonomous Systems
    as150 = createAutonomousSystem(150)
    as2 = createAutonomousSystem(2)
    as151 = createAutonomousSystem(151)

    # Configure AS150: 1 Router, 1 Network
    r150 = as150.addRouter("r150")
    n150 = as150.addNetwork("n150", 10.0.0.0, 24)
    r150.addInterface(n150)
    createHostsOnNetwork(n150, 5)

    # Configure AS2: 2 Routers, 1 Network
    r2a = as2.addRouter("r2a")
    r2b = as2.addRouter("r2b")
    n2 = as2.addNetwork("n2", 192.168.0.0, 24)
    r2a.addInterface(n2)
    r2b.addInterface(n2)
    createHostsOnNetwork(n2, 5)

    # Configure AS151: 1 Router, 1 Network
    r151 = as151.addRouter("r151")
    n151 = as151.addNetwork("n151", 172.16.0.0, 24)
    r151.addInterface(n151)
    createHostsOnNetwork(n151, 5)

    # Create Internet Exchanges
    ix100 = emu.addIx("ix100")
    ix101 = emu.addIx("ix101")

    # Connect AS150 and AS2 via IX 100
    link150_2_100 = ix100.addLink(r150, r2a)
    ix100.addLink(r2a, r150)  # Bidirectional setup if needed by specific version, usually addLink handles it
    # Standard seedemu IX link creation
    ix100.addLink(r150, r2a)

    # Connect AS2 and AS151 via IX 101
    ix101.addLink(r2b, r151)

    # Create BGP Attacker Component
    attacker = BgpAttackerComponent()
    attacker.setPrefix("172.16.0.0/24")  # Hijacking AS151's prefix
    attacker.setAsn(65000)  # Attacker ASN

    # Join Attacker to IX 100
    ix100.addLink(attacker, r2a)

    # Establish Private Peering Relationships
    # AS150 and AS2 at IX 100
    ix100.addPrivatePeering(r150, r2a)
    # AS151 and AS2 at IX 101
    ix101.addPrivatePeering(r151, r2b)
    # Attacker and AS2 at IX 100
    ix100.addPrivatePeering(attacker, r2a)

    # Merge components
    emu.shouldMerge(as150)
    emu.shouldMerge(as2)
    emu.shouldMerge(as151)
    emu.shouldMerge(attacker)

    # Compile and Run
    emu.compile()
    emu.run()

if __name__ == "__main__":
    main()