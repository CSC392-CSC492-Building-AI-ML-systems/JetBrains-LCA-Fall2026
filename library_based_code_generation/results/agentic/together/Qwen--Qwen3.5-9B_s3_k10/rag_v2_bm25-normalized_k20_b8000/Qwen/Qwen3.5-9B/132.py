import bcc
import time
import sys

def get_symbol_of_indirect_function(bcc, symbol_name):
    try:
        return bcc.bcc_symbol.get_symbol(symbol_name)
    except Exception:
        return None

def find_offset_of_implementation_function(bcc, symbol_name, resolver_addr, impl_addr):
    try:
        return impl_addr - resolver_addr
    except Exception:
        return 0

def setup_bpf_programs(bcc, symbol_name, impl_offset):
    # Define the counting BPF program
    count_prog = bcc.BPF(text="""
        BPF_HASH(counts, u64);
        int kprobe__strlen(void *ctx, u64 *args) {
            u64 ret = *(u64 *)args[0];
            counts.increment(ret);
            return 0;
        }
    """)
    
    # Define the submitter BPF program to set addresses
    submit_prog = bcc.BPF(text="""
        BPF_KSYM ksym;
        int kprobe__submit(void *ctx, u64 *args) {
            u64 addr = *(u64 *)args[0];
            ksym = BPF_KSYM(addr);
            return 0;
        }
    """)
    
    return count_prog, submit_prog

def main():
    bcc = bcc.BPF()
    
    # Get the symbol of the indirect function (strlen)
    symbol = get_symbol_of_indirect_function(bcc, "strlen")
    if not symbol:
        print("Failed to get symbol for strlen")
        sys.exit(1)
    
    # Get user functions and addresses
    try:
        user_funcs = bcc.get_user_functions_and_addresses(symbol)
        if not user_funcs:
            print("No user functions found")
            sys.exit(1)
        
        resolver_addr = user_funcs[0]
        impl_addr = user_funcs[1]
    except Exception as e:
        print(f"Error getting user functions: {e}")
        sys.exit(1)
    
    # Find offset of implementation function
    impl_offset = find_offset_of_implementation_function(bcc, "strlen", resolver_addr, impl_addr)
    
    # Setup BPF programs
    count_prog, submit_prog = setup_bpf_programs(bcc, "strlen", impl_offset)
    
    # Load and attach programs
    try:
        count_prog.load()
        submit_prog.load()
        
        # Attach counting program to implementation function
        count_prog.attach_kprobe(event=f"strlen+{impl_offset}", fn_name="kprobe__strlen")
        
        # Attach submitter program to resolver function
        submit_prog.attach_kprobe(event="strlen", fn_name="kprobe__submit")
    except Exception as e:
        print(f"Error attaching programs: {e}")
        sys.exit(1)
    
    # Main loop
    while True:
        try:
            time.sleep(1)
            
            # Print histogram
            print("Histogram of strlen return values:")
            for k, v in count_prog.get_table("counts").items():
                print(f"  {k}: {v}")
            
            # Clear histogram
            count_prog.get_table("counts").clear()
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()