from server import PromptServer

from .cloud_generate_text import migrate_legacy_prompt
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

if prompt_server := getattr(PromptServer, "instance", None):
    prompt_server.add_on_prompt_handler(migrate_legacy_prompt)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
