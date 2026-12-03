from seed_emulator import *

# 1. Create Transit AS
transit_as = make_transit_as()
transit_as.name = "Transit ISP"
# Create two internet exchanges
transit_as.add_internet_exchange("IX-Primary", "Primary Internet Exchange")
transit_as.add_internet_exchange("IX-Secondary", "Secondary Internet Exchange")
# Create three internal networks
transit_as.add_internal_network("Net-1", "10.0.1.0/24")
transit_as.add_internal_network("Net-2", "10.0.2.0/24")
transit_as.add_internal_network("Net-3", "10.0.3.0/24")
# Create four routers linked in a linear structure
r1 = transit_as.add_router("Router-1")
r2 = transit_as.add_router("Router-2")
r3 = transit_as.add_router("Router-3")
r4 = transit_as.add_router("Router-4")
transit_as.link_routers(r1, r2)
transit_as.link_routers(r2, r3)
transit_as.link_routers(r3, r4)

# 2. Create Stub ASes
# Stub AS 1
stub_as_1 = make_stub_as("Stub-1")
stub_as_1.add_internal_network("Stub1-Net", "192.168.1.0/24")
router_1 = stub_as_1.add_router("Stub1-Router")
host_1 = stub_as_1.add_host("Host-1")
host_2 = stub_as_1.add_host("Host-2")
# Install additional software and create account for first host
host_1.install_software("WebServer")
host_1.create_account("admin", "password123")

# Stub AS 2
stub_as_2 = make_stub_as("Stub-2")
stub_as_2.add_internal_network("Stub2-Net", "192.168.2.0/24")
router_2 = stub_as_2.add_router("Stub2-Router")
host_3 = stub_as_2.add_host("Host-3")
host_4 = stub_as_2.add_host("Host-4")
host_3.install_software("Database")
host_3.create_account("dbadmin", "securepass")

# Stub AS 3 (using utility function)
stub_as_3 = make_stub_as_with_hosts("Stub-3", 2)
stub_as_3.add_internal_network("Stub3-Net", "192.168.3.0/24")
router_3 = stub_as_3.add_router("Stub3-Router")
host_5 = stub_as_3.get_host(0)
host_6 = stub_as_3.get_host(1)
host_5.install_software("MailServer")
host_5.create_account("mail", "mailpass")

# 3. Establish BGP Peering
ebgp_layer = EbgpLayer()
# Set transit AS as ISP for all stub ASes
ebgp_layer.add_provider(transit_as)
ebgp_layer.add_customer(stub_as_1)
ebgp_layer.add_customer(stub_as_2)
ebgp_layer.add_customer(stub_as_3)

# Direct peering between two stub ASes
ebgp_layer.add_peering(stub_as_1, stub_as_2)

# 4. Create Web Service Layer
web_service_layer = WebServiceLayer()
ws_node_1 = web_service_layer.add_web_service_node("WS-Node-1")
ws_node_2 = web_service_layer.add_web_service_node("WS-Node-2")

# Bind virtual nodes to physical nodes (assuming physical nodes exist or are created)
# For demonstration, we assume physical nodes are available or create placeholders
physical_node_1 = PhysicalNode("Phys-1")
physical_node_2 = PhysicalNode("Phys-2")
web_service_layer.bind_virtual_to_physical(ws_node_1, physical_node_1)
web_service_layer.bind_virtual_to_physical(ws_node_2, physical_node_2)

# 5. Add layers to emulator and save
emulator = makeEmulatorBaseWith5StubASAndHosts()
# Manually adjust to match our specific setup if the base function doesn't fit perfectly, 
# but here we assume we are building upon the base or replacing it.
# Since the instruction asks to add created layers, we simulate adding them to an existing base or creating a new one.
# Let's create a new emulator instance and add our components.
emulator = Emulator()
emulator.add_layer(transit_as)
emulator.add_layer(stub_as_1)
emulator.add_layer(stub_as_2)
emulator.add_layer(stub_as_3)
emulator.add_layer(ebgp_layer)
emulator.add_layer(web_service_layer)

# Save to component file
emulator.save_to_component_file("emulator_component.json")

# 6. Render emulator and change display names
emulator.render()
# Find nodes hosting web services and change their display names
ws_nodes = getVirtualNodes(emulator, "WebService")
for node in ws_nodes:
    node.display_name = f"Rendered-{node.name}"

# 7. Compile emulator using Docker with custom images
# Define custom images
docker_config = {
    "base_image": "ubuntu:20.04",
    "custom_images": [
        {"name": "seed-app", "source": "dockerhub:seed-emulator/app:latest"},
        {"name": "seed-db", "source": "local:seed-database:v1"}
    ]
}

# Generate Docker files
generate_docker_files(docker_config, "output/dockerfiles")

# Copy base container image to output folder
copy_base_image("ubuntu:20.04", "output/base_image.tar")

# Final compilation step (simulated as per instruction flow)
# up_emulator(emulator) # Uncomment to actually run the emulator if needed
print("Emulator generation and Docker configuration complete.")