"""ComfyUI-Ideogram_Deforum: SyntaxDiffusion's ideogram-deforum as a ComfyUI node."""
from comfy_api.latest import ComfyExtension, io

from .nodes import IdeogramDeforumFlight, IdeogramDeforumCamera, IdeogramDeforumSettings, Eyes4AIDeforumAudioControl, Eyes4AIDeforumAudioMotionPattern, Eyes4AIDeforumBeatLockedMotion, Eyes4AIDeforumBeatChoreography


class IdeogramDeforumExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [IdeogramDeforumFlight, IdeogramDeforumCamera, IdeogramDeforumSettings, Eyes4AIDeforumAudioControl, Eyes4AIDeforumAudioMotionPattern, Eyes4AIDeforumBeatLockedMotion, Eyes4AIDeforumBeatChoreography]


async def comfy_entrypoint() -> ComfyExtension:
    return IdeogramDeforumExtension()
