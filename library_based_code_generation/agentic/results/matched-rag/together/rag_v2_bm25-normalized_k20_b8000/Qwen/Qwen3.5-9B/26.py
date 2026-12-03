from seedemu import *

def main():
    # Create the emulator
    emu = createEmulation()

    # Create Internet Exchanges with custom display names
    iex1 = emu.createInternetExchange("IX1")
    iex2 = emu.createInternetExchange("IX2")
    iex3 = emu.createInternetExchange("IX3")

    # Create Transit Autonomous Systems
    transit_as1 = emu.createAutonomousSystem(64512, "TransitAS1")
    transit_as2 = emu.createAutonomousSystem(64513, "TransitAS2")

    # Create single-homed stub Autonomous Systems with various services
    stub_as1 = emu.createAutonomousSystem(65001, "StubAS1")
    stub_as2 = emu.createAutonomousSystem(65002, "StubAS2")
    stub_as3 = emu.createAutonomousSystem(65003, "StubAS3")

    # Add a host with a customized IP address to one of the Autonomous Systems
    host1 = stub_as1.addHost("host1", "192.168.1.10")
    host1.addService(WebServer())

    # Create a real-world Autonomous System
    real_world_as = emu.createAutonomousSystem(15169, "Google")

    # Enable remote access to one of the Autonomous System's network
    stub_as1.enableRemoteAccess()

    # Set up peering via a route server
    route_server = iex1.addRouteServer()
    transit_as1.addPeering(route_server)
    transit_as2.addPeering(route_server)
    stub_as1.addPeering(route_server)
    stub_as2.addPeering(route_server)
    stub_as3.addPeering(route_server)
    real_world_as.addPeering(route_server)

    # Private peering with different peer relationships
    transit_as1.addPrivatePeering(transit_as2)
    stub_as1.addPrivatePeering(stub_as2)
    stub_as2.addPrivatePeering(stub_as3)
    real_world_as.addPrivatePeering(transit_as1)

    # Add layers to the emulator
    emu.addLayer(Base())
    emu.addLayer(Routing())
    emu.addLayer(Ebgp())
    emu.addLayer(Ibgp())
    emu.addLayer(Ospf())
    emu.addLayer(WebService())

    # Save the emulator to a component file
    emu.save("emulator.json")

    # Render and compile the emulator
    emu.render()
    emu.compile()

    print("Emulation environment created successfully.")

if __name__ == "__main__":
    main()