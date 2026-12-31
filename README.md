# learnagentai-langchain-python

# Activate Python Virtual Environment
python3 -m venv .venv
source .venv/bin/activate

# Install Langraph Studio
pip install -U "langgraph-cli[inmem]"
langgraph dev

# Deactivate  Python Virtual Environment
deactivate

# Install Dependencies
python3 -m pip install -r requirements.txt

# 01_Foundational_Models!
python3 01_foundational_models.py
python3 01_1_prompting.py
python3 02_tools.py
python3 02_1_tools.py
python3 03_memory.py
python3 04_multimodal.py
python3 05_personal_chef_1.py
python3 06_mcp.py
python3 06_mcp_1.py
python3 06_mcp_travelagent

# Thanks
Langchain Academy