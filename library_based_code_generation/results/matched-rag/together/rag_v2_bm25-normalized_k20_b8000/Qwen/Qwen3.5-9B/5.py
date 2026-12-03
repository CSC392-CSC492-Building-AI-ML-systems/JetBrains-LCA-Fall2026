from seedemu import *

# Initialize the emulator
emulator = makeEmulatorBaseWith5StubASAndHosts()

# Create Internet Exchange
ix = createInternetExchange("IX-001")
ix.displayName = "Primary Internet Exchange"
ix.description = "Main IX for peering"
setInternetExchange(emulator, ix)

# Create three Autonomous Systems
as_list = []
for i in range(3):
    asn = 64512 + i
    as_obj = createAutonomousSystem(asn)
    as_obj.displayName = f"AS-{asn}"
    as_obj.description = f"Autonomous System {asn}"
    
    # Create network
    net = Network(f"Net-{asn}")
    net.displayName = f"Network {asn}"
    net.description = f"Internal network for AS {asn}"
    
    # Create router joining two networks (loopback and external)
    router = Router(f"Router-{asn}")
    router.displayName = f"Router {asn}"
    router.description = f"Core router for AS {asn}"
    
    # Create two networks for the router to join
    net1 = Network(f"Net1-{asn}")
    net1.displayName = f"Net1 {asn}"
    net1.description = f"First network segment"
    
    net2 = Network(f"Net2-{asn}")
    net2.displayName = f"Net2 {asn}"
    net2.description = f"Second network segment"
    
    # Add router to both networks
    net1.addRouter(router)
    net2.addRouter(router)
    
    # Create host joining one network
    host = Host(f"Host-{asn}")
    host.displayName = f"Host {asn}"
    host.description = f"End host in AS {asn}"
    net1.addHost(host)
    
    # Install web service on a virtual node
    vNode = VirtualNode(f"WebNode-{asn}")
    vNode.displayName = f"Web Node {asn}"
    vNode.description = f"Virtual node hosting web service"
    web_service = PoAServer()
    web_service.bindTo(vNode)
    host.addService(web_service)
    
    # Bind virtual node to host
    host.addNode(vNode)
    
    # Configure AS
    __configureAutonomousSystem(as_obj, [net1, net2])
    as_list.append(as_obj)

# Peer ASes with Internet Exchange
for as_obj in as_list:
    as_obj.joinInternetExchange(ix)

# Add all layers to emulator
for as_obj in as_list:
    emulator.add(as_obj)

# Render and compile
emulator.render()
emulator.compileDocker(enableInternetMap=True)