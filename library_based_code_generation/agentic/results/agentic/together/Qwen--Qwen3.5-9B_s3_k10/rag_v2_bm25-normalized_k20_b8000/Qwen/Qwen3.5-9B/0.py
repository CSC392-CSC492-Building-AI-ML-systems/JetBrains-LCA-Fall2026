from seedemu import *

def main():
    # Create the emulator
    emu = makeEmulatorBaseWith10StubASAndHosts()
    
    # Create Autonomous Systems
    as1 = createAutonomousSystem(1)
    as2 = createAutonomousSystem(2)
    as3 = createAutonomousSystem(3)
    
    # Configure AS1
    __configureAutonomousSystem(as1)
    # Create hosts and router in AS1
    hosts1 = createHostsOnNetwork(as1, 10)
    router1 = as1.getRouter()
    router1.joinInternetExchange()
    
    # Configure AS2
    __configureAutonomousSystem(as2)
    # Create hosts and router in AS2
    hosts2 = createHostsOnNetwork(as2, 10)
    router2 = as2.getRouter()
    router2.joinInternetExchange()
    
    # Configure AS3
    __configureAutonomousSystem(as3)
    # Create hosts and router in AS3
    hosts3 = createHostsOnNetwork(as3, 10)
    router3 = as3.getRouter()
    router3.joinInternetExchange()
    
    # Add Domain Name Caching Service
    dns_server = DomainNameCachingService()
    dns_server.installOn(hosts1[0])
    dns_server.installOn(hosts2[0])
    dns_server.installOn(hosts3[0])
    
    # Add bindings for DNS service
    dns_server.addBinding("example.com", "192.168.1.1")
    dns_server.addBinding("test.org", "192.168.1.2")
    
    # Add eBGP layer with private peerings
    emu.addLayer(EBGP())
    emu.addLayer(AS1())
    emu.addLayer(AS2())
    emu.addLayer(AS3())
    
    # Add private peerings between ASes
    emu.addPeer(as1.getRouter(), as2.getRouter(), "10.0.0.1", "10.0.0.2")
    emu.addPeer(as2.getRouter(), as3.getRouter(), "10.0.0.3", "10.0.0.4")
    
    # Add all layers to the emulator
    emu.addLayer(Base())
    emu.addLayer(Routing())
    emu.addLayer(eBGP())
    
    # Dump the state of the emulator to a binary file
    emu.dump("emulation_state.bin")

if __name__ == "__main__":
    main()