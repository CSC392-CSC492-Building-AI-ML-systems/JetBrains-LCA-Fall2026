from seed_emulator import createEmulation, makeStubAsWithHosts, WebService, joinInternetExchange, configureAsEvpnProvider, gen_emulation_files, make_user_as, markAsStub

def main():
    # Create the emulation base
    emulation = createEmulation()

    # Create AS150
    as150 = makeStubAsWithHosts(150)
    web150 = as150.getHost('web')
    router150 = as150.getHost('router0')
    net150 = as150.getNetwork('net0')
    web150.join(net150)
    router150.join(net150)
    web150.install(WebService())

    # Create AS151
    as151 = makeStubAsWithHosts(151)
    web151 = as151.getHost('web')
    router151 = as151.getHost('router0')
    net151 = as151.getNetwork('net0')
    web151.join(net151)
    router151.join(net151)
    web151.install(WebService())

    # Create AS152
    as152 = makeStubAsWithHosts(152)
    web152 = as152.getHost('web')
    router152 = as152.getHost('router0')
    net152 = as152.getNetwork('net0')
    web152.join(net152)
    router152.join(net152)
    web152.install(WebService())

    # Create Internet Exchange 100
    iex100 = emulation.createInternetExchange(100)

    # Join AS150 and AS151 to IEX 100
    router150.join(iex100)
    router151.join(iex100)

    # Configure AS150 as EVPN provider for AS152
    configureAsEvpnProvider(as150, as152)

    # Create cross connection between router150 and router152
    # Assuming a direct link creation method exists or using a shared network for simplicity if not specified
    # Here we create a temporary network for the cross connection if not provided by library defaults
    cross_net = emulation.createNetwork('cross_net')
    router150.join(cross_net)
    router152.join(cross_net)

    # Generate emulation files
    output_dir = './cross-connect'
    gen_emulation_files(emulation, output_dir)

if __name__ == '__main__':
    main()