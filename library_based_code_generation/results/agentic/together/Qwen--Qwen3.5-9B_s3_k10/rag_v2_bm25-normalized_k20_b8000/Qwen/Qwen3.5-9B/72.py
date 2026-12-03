from seed_emulator import createEmulation, makeStubAsWithHosts, WebService, joinInternetExchange, configureAsEvpnProvider, gen_emulation_files, make_user_as, markAsStub

def main():
    # Create the emulation base
    emulation = createEmulation()

    # Create AS150
    as150 = makeStubAsWithHosts(emulation, 150)
    web150 = as150.getHost('web')
    router150 = as150.getHost('router0')
    web150.installService(WebService())
    net0_150 = as150.createNetwork('net0')
    web150.joinNetwork(net0_150)
    router150.joinNetwork(net0_150)

    # Create AS151
    as151 = makeStubAsWithHosts(emulation, 151)
    web151 = as151.getHost('web')
    router151 = as151.getHost('router0')
    web151.installService(WebService())
    net0_151 = as151.createNetwork('net0')
    web151.joinNetwork(net0_151)
    router151.joinNetwork(net0_151)

    # Create AS152
    as152 = makeStubAsWithHosts(emulation, 152)
    web152 = as152.getHost('web')
    router152 = as152.getHost('router0')
    web152.installService(WebService())
    net0_152 = as152.createNetwork('net0')
    web152.joinNetwork(net0_152)
    router152.joinNetwork(net0_152)

    # Cross connection between AS150 and AS152 routers
    router150.connectTo(router152)

    # Create Internet Exchange 100
    iex100 = emulation.createInternetExchange(100)

    # AS150 and AS151 peers on IEX 100
    as150.joinInternetExchange(iex100)
    as151.joinInternetExchange(iex100)

    # AS150 is provider for AS152 (EVPN)
    configureAsEvpnProvider(emulation, as150, as152)

    # Mark AS151 as stub (optional based on typical topology, but good practice if not core)
    markAsStub(emulation, as151)

    # Generate emulation files
    output_dir = './cross-connect'
    gen_emulation_files(emulation, output_dir, docker=True, self_managed_network=True)

if __name__ == '__main__':
    main()