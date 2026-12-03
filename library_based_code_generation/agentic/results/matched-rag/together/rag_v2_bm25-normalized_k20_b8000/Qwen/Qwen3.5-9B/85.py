from expyfun import *

# Define experiment parameters
exp_name = "CRM_Exp_001"
window_size = 1024
participant = "P001"
session = "S01"
version = "v1.0"

# Prepare the CRM corpus with specific talkers
# Using talkers 1 (male) and 2 (female) at 40000 Hz sampling rate
crm_prepare_corpus(talker_numbers=[1, 2], gender=["male", "female"], sampling_rate=40000)

# Preload all talkers into memory
preload = CRMPreload()
preload.load_all_talkers()

# Read first sentence from hard drive
sentence1 = crm_sentence(talker_number=1, gender="male", from_disk=True)

# Get second sentence from memory (already preloaded)
sentence2 = crm_sentence(talker_number=2, gender="female", from_memory=True)

# Pad and align sentences at the start
padded_sentences = [pad_and_align(sentence1, sentence2, align='start')]

# Display text prompt on screen
screen_text("Experiment Ready. Press any key to begin.")

# Load padded sentences into buffer
load_buffer(padded_sentences)

# Start the stimulus
start_stimulus(exp_name, window_size, participant, session, version)

# Wait for specific duration (e.g., 5 seconds)
wait_for_click_on(timeout=5)

# Display response menu
response_menu = crm_response_menu()

# Get user response and display prompt based on it
if response_menu:
    user_response = test_crm_response_menu(response_menu)
    screen_text(f"Your response: {user_response}")

# Plot a screenshot of the experiment
plot_screen(exp_name)