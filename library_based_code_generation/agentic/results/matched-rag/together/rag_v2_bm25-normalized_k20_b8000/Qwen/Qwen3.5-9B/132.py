import bcc
import time
import sys

def get_symbol_of_indirect_function(bcc, symbol_name):
    try:
        return bcc.bcc_symbol.get_symbol(symbol_name)
    except Exception as e:
        print(f"Error getting symbol for {symbol_name}: {e}")
        return None

def find_offset_of_implementation_function(bcc, symbol_name, indirect_symbol):
    try:
        return bcc.bcc_symbol.find_offset(symbol_name, indirect_symbol)
    except Exception as e:
        print(f"Error finding offset for {symbol_name}: {e}")
        return None

def set_resolver_and_implementation_addresses(bcc, resolver_addr, impl_addr):
    try:
        bcc._add_function(resolver_addr, "resolver")
        bcc._add_function(impl_addr, "implementation")
        return True
    except Exception as e:
        print(f"Error setting addresses: {e}")
        return False

def get_indirect_function_symbol(bcc, symbol_name):
    try:
        return bcc.bcc_symbol.get_symbol(symbol_name)
    except Exception as e:
        print(f"Error getting indirect symbol: {e}")
        return None

def create_counting_program(bcc, symbol_name, impl_offset):
    try:
        code = bcc._generate_functions(
            "count_strlen",
            "kprobe:strlen",
            f"bpf_kprobe__strlen({symbol_name}, {impl_offset})",
            "u64 retval = (u64)PT_REGS_RC(ctx); histogram[retval]++;"
        )
        return code
    except Exception as e:
        print(f"Error creating counting program: {e}")
        return None

def main():
    bcc = bcc.BPF()
    symbol_name = "strlen"
    indirect_symbol = get_indirect_function_symbol(bcc, symbol_name)
    
    if not indirect_symbol:
        print("Failed to get indirect symbol")
        return

    impl_offset = find_offset_of_implementation_function(bcc, symbol_name, indirect_symbol)
    if impl_offset is None:
        print("Failed to find implementation offset")
        return

    counting_code = create_counting_program(bcc, symbol_name, impl_offset)
    if not counting_code:
        print("Failed to create counting program")
        return

    try:
        bpf = bcc.BPF(text=counting_code)
        bpf.attach_kprobe(event=f"strlen_{symbol_name}", fn_name="count_strlen")
    except Exception as e:
        print(f"Error attaching kprobe: {e}")
        return

    histogram = bpf.get_table("histogram")
    
    try:
        while True:
            time.sleep(1)
            print("Histogram:")
            for key, value in histogram.items():
                print(f"  {key}: {value}")
            histogram.clear()
    except KeyboardInterrupt:
        print("\nExiting...")
        bpf.close()

if __name__ == "__main__":
    main()