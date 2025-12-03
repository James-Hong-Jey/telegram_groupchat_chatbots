import os
from dotenv import load_dotenv, dotenv_values
from TelegramBot import MasterBot, BaseBot # Assuming BaseBot is imported/available

# --- 1. Load Global/Shared Configuration ---
load_dotenv('persona_envs/.env_global')
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH", "chat_log.txt") # Use one shared log file

DEFAULT_LLM_PARAMS = {
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.8")),
    "top_p": float(os.getenv("LLM_TOP_P", "0.97")),
    "top_k": int(os.getenv("LLM_TOP_K", "150")),
}

# --- 2. Load Personality Envs --- 

# List of all personality files you want to load
PERSONALITY_FILES = [
    # First bot is MasterBot
    'persona_envs/.env_name1', 
    'persona_envs/.env_name2', 
    # Typically it works with like maximum 4? On a 4070 Ti w 16GB RAM
    # RAM I think is the bottleneck here though
]

# Load configurations into a list of dictionaries
bot_configs = []
for file_path in PERSONALITY_FILES:
    # dotenv_values loads variables from the file into a dictionary
    bot_config = dotenv_values(file_path)
    
    # Merge with global/default parameters
    config = {
        **DEFAULT_LLM_PARAMS, # Include default LLM settings
        **bot_config,          # Personality specific settings overwrite defaults
        "LOG_FILE_PATH": LOG_FILE_PATH
    }
    bot_configs.append(config)



# --- 3. Instantiate Bots ---

# The first bot in the list will be the MasterBot, which will control the polling.
master_config = bot_configs[0]

# Prepare the child bots list
child_bot_configs = bot_configs[1:]
child_bots = []

# Instantiate all BaseBots (they will be managed by the MasterBot)
for config in child_bot_configs:
    print(f"Initialising Bot for", config["BOT_NAME"], "\n")
    child_bots.append(BaseBot(
        TOKEN=config["TOKEN"],
        BOT_USERNAME=config["BOT_USERNAME"],
        NAME=config["BOT_NAME"],
        MODEL_NAME=config["MODEL_NAME"], 
        PERSONALITY=config["BOT_PERSONALITY"],
        # BaseBot must be updated to accept these arguments
    ))

# Instantiate the MasterBot
print(f"Initialising MasterBot for", config["BOT_NAME"], "\n")
master = MasterBot(
    TOKEN=master_config["TOKEN"],
    BOT_USERNAME=master_config["BOT_USERNAME"],
    MODEL_NAME=master_config["MODEL_NAME"], 
    NAME=master_config["BOT_NAME"],
    PERSONALITY=master_config["BOT_PERSONALITY"],
    BOTS=child_bots, # Pass the list of other bots
    LOG_FILE_PATH=master_config["LOG_FILE_PATH"]
)

master.run()