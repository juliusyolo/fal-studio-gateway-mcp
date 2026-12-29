"""Curated 2026 SOTA fal.ai model catalog, offline pricing table, and OpenAPI 3.0 schema extraction."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

CATEGORIES = (
    "text-to-video",
    "image-to-video",
    "text-to-image",
    "image-to-image",
    "audio",
    "avatar",
    "vector",
    "training",
)

# Conservative fallback rate when an endpoint is not in the curated catalog and live pricing is unavailable
UNKNOWN_ENDPOINT_FALLBACK_USD = 0.10

CURATED_MODELS: List[Dict[str, Any]] = [
    {
        "endpoint_id": "fal-ai/veo3.1",
        "display_name": "Google Veo 3.1 (Text-to-Video)",
        "category": "text-to-video",
        "description": "Google's flagship 2026 cinematic text-to-video generator with synchronized native audio, realistic physics, and 1080p output.",
        "tags": ["sota-2026", "native-audio", "cinema", "1080p", "veo"],
        "unit_price": 0.40,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 8.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Detailed scene, camera, lighting, and audio prompt."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16"], "description": "Output aspect ratio."},
            {"name": "duration", "type": "string", "required": False, "default": "8s", "enum": ["4s", "6s", "8s"], "description": "Generated clip duration."},
            {"name": "resolution", "type": "string", "required": False, "default": "720p", "enum": ["720p", "1080p"], "description": "Output video resolution."},
            {"name": "generate_audio", "type": "boolean", "required": False, "default": True, "description": "Generate synchronized speech, foley, and ambience."},
            {"name": "negative_prompt", "type": "string", "required": False, "description": "Elements to avoid in generation."},
            {"name": "seed", "type": "integer", "required": False, "description": "Optional reproducibility seed."},
        ],
    },
    {
        "endpoint_id": "fal-ai/veo3.1/fast",
        "display_name": "Google Veo 3.1 Fast (Text-to-Video)",
        "category": "text-to-video",
        "description": "High-throughput, cost-optimized Veo 3.1 variant for rapid storyboarding, ad iteration, and native-audio drafts.",
        "tags": ["sota-2026", "fast", "native-audio", "veo", "budget-friendly"],
        "unit_price": 0.15,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 8.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Text prompt describing video action and sound."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16"], "description": "Output aspect ratio."},
            {"name": "duration", "type": "string", "required": False, "default": "8s", "enum": ["4s", "6s", "8s"], "description": "Generated clip duration."},
            {"name": "resolution", "type": "string", "required": False, "default": "720p", "enum": ["720p", "1080p"], "description": "Output video resolution."},
            {"name": "generate_audio", "type": "boolean", "required": False, "default": True, "description": "Generate synchronized audio track."},
        ],
    },
    {
        "endpoint_id": "fal-ai/veo3.1/image-to-video",
        "display_name": "Google Veo 3.1 (Image-to-Video)",
        "category": "image-to-video",
        "description": "Animate a reference keyframe into cinematic Veo 3.1 video with coherent camera movement and native audio.",
        "tags": ["sota-2026", "i2v", "native-audio", "veo", "keyframe"],
        "unit_price": 0.40,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 8.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Motion, camera, and audio direction from the starting frame."},
            {"name": "image_url", "type": "string", "required": True, "description": "Starting reference image URL or local file path."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "auto", "enum": ["auto", "16:9", "9:16"], "description": "Output aspect ratio."},
            {"name": "duration", "type": "string", "required": False, "default": "8s", "enum": ["4s", "6s", "8s"], "description": "Clip duration."},
            {"name": "generate_audio", "type": "boolean", "required": False, "default": True, "description": "Generate synchronized audio."},
        ],
    },
    {
        "endpoint_id": "kling/v4/text-to-video",
        "display_name": "Kling v4 (Text-to-Video)",
        "category": "text-to-video",
        "description": "Kling 4th-generation video model delivering fluid human motion, multi-shot coherence, and crisp cinematic rendering.",
        "tags": ["sota-2026", "kling", "motion", "cinema"],
        "unit_price": 0.14,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Scene and motion prompt."},
            {"name": "duration", "type": "string", "required": False, "default": "5", "enum": ["5", "10"], "description": "Duration in seconds."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16", "1:1"], "description": "Video aspect ratio."},
            {"name": "negative_prompt", "type": "string", "required": False, "description": "Negative prompt."},
            {"name": "cfg_scale", "type": "number", "required": False, "default": 0.5, "description": "Prompt adherence guidance scale."},
        ],
    },
    {
        "endpoint_id": "kling/v4/image-to-video",
        "display_name": "Kling v4 (Image-to-Video)",
        "category": "image-to-video",
        "description": "Animate reference imagery with Kling v4's expressive character motion, camera trajectories, and end-frame control.",
        "tags": ["sota-2026", "kling", "i2v", "character-motion"],
        "unit_price": 0.14,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Desired motion and camera prompt."},
            {"name": "image_url", "type": "string", "required": True, "description": "Start keyframe image URL or local path."},
            {"name": "tail_image_url", "type": "string", "required": False, "description": "Optional end keyframe image URL or local path."},
            {"name": "duration", "type": "string", "required": False, "default": "5", "enum": ["5", "10"], "description": "Duration in seconds."},
            {"name": "negative_prompt", "type": "string", "required": False, "description": "Negative prompt."},
        ],
    },
    {
        "endpoint_id": "fal-ai/kling-video/v3/standard/image-to-video",
        "display_name": "Kling Video v3 Standard (Image-to-Video)",
        "category": "image-to-video",
        "description": "Production workhorse Kling v3 Standard image-to-video model balancing strong visual fidelity with economical per-second cost.",
        "tags": ["kling", "i2v", "standard", "budget-friendly"],
        "unit_price": 0.08,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Motion prompt for animating the input image."},
            {"name": "image_url", "type": "string", "required": True, "description": "Input image URL or local file path."},
            {"name": "duration", "type": "string", "required": False, "default": "5", "enum": ["5", "10"], "description": "Clip length in seconds."},
            {"name": "cfg_scale", "type": "number", "required": False, "default": 0.5, "description": "Classifier-free guidance scale."},
        ],
    },
    {
        "endpoint_id": "bytedance/seedance-2.0/fast/text-to-video",
        "display_name": "ByteDance Seedance 2.0 Fast (Text-to-Video)",
        "category": "text-to-video",
        "description": "ByteDance Seedance 2.0 fast text-to-video engine with dynamic choreography, crisp temporal stability, and low latency.",
        "tags": ["sota-2026", "seedance", "fast", "choreography", "1080p"],
        "unit_price": 0.09,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Video prompt."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16", "1:1", "4:3"], "description": "Aspect ratio."},
            {"name": "duration", "type": "string", "required": False, "default": "5", "enum": ["5", "10"], "description": "Video duration in seconds."},
            {"name": "resolution", "type": "string", "required": False, "default": "720p", "enum": ["480p", "720p", "1080p"], "description": "Output resolution."},
            {"name": "camera_fixed", "type": "boolean", "required": False, "default": False, "description": "Lock camera position."},
        ],
    },
    {
        "endpoint_id": "bytedance/seedance-2.0/us/image-to-video",
        "display_name": "ByteDance Seedance 2.0 US (Image-to-Video)",
        "category": "image-to-video",
        "description": "US-hosted ByteDance Seedance 2.0 image-to-video endpoint for smooth commercial product and character animation.",
        "tags": ["sota-2026", "seedance", "us-region", "i2v"],
        "unit_price": 0.12,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Animation prompt."},
            {"name": "image_url", "type": "string", "required": True, "description": "Keyframe image URL or local file path."},
            {"name": "duration", "type": "string", "required": False, "default": "5", "enum": ["5", "10"], "description": "Duration in seconds."},
            {"name": "resolution", "type": "string", "required": False, "default": "720p", "enum": ["480p", "720p", "1080p"], "description": "Output resolution."},
        ],
    },
    {
        "endpoint_id": "sand-ai/magi-2/text-to-video",
        "display_name": "Sand AI MAGI-2 1080p (Text-to-Video + Audio)",
        "category": "text-to-video",
        "description": "Sand AI's open-weight 482B MoE video foundation model on fal.ai: native 1080p cinema generation (4–30s) with synchronized 44.1kHz stereo audio, multi-shot storytelling, and strong prompt adherence.",
        "tags": ["sota-2026", "magi-2", "sand-ai", "native-audio", "1080p", "open-weight"],
        "unit_price": 0.10,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Detailed scene, camera, lighting, dialogue, and audio prompt."},
            {"name": "duration", "type": "integer", "required": False, "default": 5, "minimum": 4, "maximum": 30, "description": "Clip duration in integer seconds (4–30)."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16", "21:9", "1:1", "4:3", "3:4"], "description": "Output aspect ratio."},
            {"name": "generate_audio", "type": "boolean", "required": False, "default": True, "description": "Generate synchronized 44.1kHz stereo dialogue, foley, and ambience."},
            {"name": "enable_prompt_expansion", "type": "boolean", "required": False, "default": True, "description": "Expand prompt automatically for richer visual and audio detail."},
            {"name": "seed", "type": "integer", "required": False, "description": "Optional reproducibility seed."},
        ],
    },
    {
        "endpoint_id": "sand-ai/magi-2/image-to-video",
        "display_name": "Sand AI MAGI-2 1080p (Image-to-Video + Audio)",
        "category": "image-to-video",
        "description": "Animate a starting keyframe (with optional end keyframe) into native 1080p cinema video up to 30s with synchronized stereo audio powered by Sand AI MAGI-2.",
        "tags": ["sota-2026", "magi-2", "sand-ai", "i2v", "native-audio", "1080p"],
        "unit_price": 0.10,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "image_url", "type": "string", "required": True, "description": "Starting reference image URL or local file path."},
            {"name": "last_image_url", "type": "string", "required": False, "description": "Optional end keyframe image URL or local file path for first-to-last-frame transitions."},
            {"name": "prompt", "type": "string", "required": False, "description": "Motion, camera, dialogue, and sound direction from the starting frame."},
            {"name": "duration", "type": "integer", "required": False, "default": 5, "minimum": 4, "maximum": 30, "description": "Clip duration in integer seconds (4–30)."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16", "21:9", "1:1", "4:3", "3:4"], "description": "Output aspect ratio."},
            {"name": "generate_audio", "type": "boolean", "required": False, "default": True, "description": "Generate synchronized 44.1kHz stereo audio."},
            {"name": "enable_prompt_expansion", "type": "boolean", "required": False, "default": True, "description": "Expand prompt automatically for richer detail."},
            {"name": "seed", "type": "integer", "required": False, "description": "Optional reproducibility seed."},
        ],
    },
    {
        "endpoint_id": "sand-ai/magi-2/reference-to-video",
        "display_name": "Sand AI MAGI-2 1080p (Reference-to-Video + Audio)",
        "category": "image-to-video",
        "description": "Multi-reference subject, scene, motion, and voice consistency video generator (up to 10 images, 5 videos, and 5 audio clips via @Image1/@Video1 tags) in native 1080p with synchronized audio.",
        "tags": ["sota-2026", "magi-2", "sand-ai", "r2v", "multi-reference", "native-audio", "1080p"],
        "unit_price": 0.10,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Prompt referencing assets with @Image1, @Video1, or @Audio1 tags."},
            {"name": "reference_image_urls", "type": "array", "required": False, "description": "Up to 10 reference image URLs or local file paths for subject/scene consistency."},
            {"name": "reference_video_urls", "type": "array", "required": False, "description": "Up to 5 reference video URLs or local file paths for motion/camera transfer."},
            {"name": "reference_audio_urls", "type": "array", "required": False, "description": "Up to 5 reference audio URLs or local file paths for voice/sound guidance."},
            {"name": "duration", "type": "integer", "required": False, "default": 5, "minimum": 4, "maximum": 30, "description": "Clip duration in integer seconds (4–30)."},
            {"name": "aspect_ratio", "type": "string", "required": False, "default": "16:9", "enum": ["16:9", "9:16", "21:9", "1:1", "4:3", "3:4"], "description": "Output aspect ratio."},
            {"name": "generate_audio", "type": "boolean", "required": False, "default": True, "description": "Generate synchronized 44.1kHz stereo audio."},
            {"name": "enable_prompt_expansion", "type": "boolean", "required": False, "default": True, "description": "Expand prompt automatically for richer detail."},
            {"name": "seed", "type": "integer", "required": False, "description": "Optional reproducibility seed."},
        ],
    },
    {
        "endpoint_id": "fal-ai/flux-2-pro",
        "display_name": "FLUX.2 Pro (Text-to-Image)",
        "category": "text-to-image",
        "description": "Black Forest Labs FLUX.2 Pro flagship text-to-image model with studio photorealism, sharp typography, and prompt fidelity.",
        "tags": ["sota-2026", "flux", "photorealism", "typography", "flagship"],
        "unit_price": 0.045,
        "unit": "megapixel",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Text prompt describing the image."},
            {"name": "image_size", "type": "string", "required": False, "default": "landscape_4_3", "description": "Preset image size or {width, height} object."},
            {"name": "num_images", "type": "integer", "required": False, "default": 1, "description": "Number of images to generate."},
            {"name": "output_format", "type": "string", "required": False, "default": "jpeg", "enum": ["jpeg", "png", "webp"], "description": "Image file format."},
            {"name": "seed", "type": "integer", "required": False, "description": "Optional seed."},
            {"name": "safety_tolerance", "type": "string", "required": False, "default": "2", "description": "Safety filter tolerance (1-6)."},
        ],
    },
    {
        "endpoint_id": "fal-ai/flux-2-pro/edit",
        "display_name": "FLUX.2 Pro Edit (Image-to-Image)",
        "category": "image-to-image",
        "description": "Instruction-guided multi-image editing and restyling powered by FLUX.2 Pro with strong identity preservation.",
        "tags": ["sota-2026", "flux", "editing", "multi-reference"],
        "unit_price": 0.05,
        "unit": "megapixel",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Natural-language editing instruction."},
            {"name": "image_urls", "type": "array", "required": True, "description": "List of reference image URLs or local file paths."},
            {"name": "image_size", "type": "string", "required": False, "default": "auto", "description": "Output dimensions or 'auto'."},
            {"name": "output_format", "type": "string", "required": False, "default": "png", "enum": ["jpeg", "png", "webp"], "description": "Output format."},
            {"name": "seed", "type": "integer", "required": False, "description": "Optional seed."},
        ],
    },
    {
        "endpoint_id": "fal-ai/flux-2/turbo",
        "display_name": "FLUX.2 Turbo (Fast Text-to-Image)",
        "category": "text-to-image",
        "description": "Sub-second distilled FLUX.2 model ideal for rapid concept exploration, interactive UIs, and high-volume batch renders.",
        "tags": ["sota-2026", "flux", "fast", "low-cost", "realtime"],
        "unit_price": 0.008,
        "unit": "megapixel",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Image prompt."},
            {"name": "image_size", "type": "string", "required": False, "default": "landscape_4_3", "description": "Output image size."},
            {"name": "num_images", "type": "integer", "required": False, "default": 1, "description": "Number of images."},
            {"name": "output_format", "type": "string", "required": False, "default": "jpeg", "enum": ["jpeg", "png", "webp"], "description": "Output format."},
        ],
    },
    {
        "endpoint_id": "fal-ai/flux-pro/kontext",
        "display_name": "FLUX.1 Kontext Pro (Image-to-Image)",
        "category": "image-to-image",
        "description": "Contextual image editing model preserving subject character, composition, and lighting across iterative prompt edits.",
        "tags": ["flux", "kontext", "editing", "consistency"],
        "unit_price": 0.04,
        "unit": "image",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Contextual edit instruction."},
            {"name": "image_url", "type": "string", "required": True, "description": "Input image URL or local file path."},
            {"name": "aspect_ratio", "type": "string", "required": False, "description": "Optional output aspect ratio."},
            {"name": "num_images", "type": "integer", "required": False, "default": 1, "description": "Number of variants."},
            {"name": "output_format", "type": "string", "required": False, "default": "jpeg", "enum": ["jpeg", "png"], "description": "Output format."},
        ],
    },
    {
        "endpoint_id": "fal-ai/flux-pro/kontext/max",
        "display_name": "FLUX.1 Kontext Max (High-Precision Editing)",
        "category": "image-to-image",
        "description": "Maximum-fidelity Kontext editor for complex typography edits, product compositing, and strict visual consistency.",
        "tags": ["sota-2026", "flux", "kontext", "typography", "high-fidelity"],
        "unit_price": 0.08,
        "unit": "image",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "High-precision edit instruction."},
            {"name": "image_url", "type": "string", "required": True, "description": "Input image URL or local file path."},
            {"name": "aspect_ratio", "type": "string", "required": False, "description": "Optional aspect ratio."},
            {"name": "num_images", "type": "integer", "required": False, "default": 1, "description": "Number of images."},
            {"name": "output_format", "type": "string", "required": False, "default": "png", "enum": ["jpeg", "png"], "description": "Output format."},
        ],
    },
    {
        "endpoint_id": "fal-ai/recraft/v3/text-to-image",
        "display_name": "Recraft v3 (Design & Brand Text-to-Image)",
        "category": "text-to-image",
        "description": "Design-focused image model excelling at brand assets, long text layouts, clean vector-style illustrations, and UI art.",
        "tags": ["sota-2026", "recraft", "design", "typography", "brand"],
        "unit_price": 0.04,
        "unit": "image",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Design/image prompt."},
            {"name": "image_size", "type": "string", "required": False, "default": "square_hd", "description": "Image dimensions or preset."},
            {"name": "style", "type": "string", "required": False, "default": "realistic_image", "description": "Recraft visual style preset (e.g., realistic_image, digital_illustration, vector_illustration)."},
            {"name": "colors", "type": "array", "required": False, "description": "Optional RGB brand color palette hints."},
        ],
    },
    {
        "endpoint_id": "fal-ai/recraft/vectorize",
        "display_name": "Recraft Vectorize (Raster-to-SVG)",
        "category": "vector",
        "description": "Convert raster logos, icons, and illustrations into crisp, editable scalable SVG vector graphics.",
        "tags": ["recraft", "svg", "vector", "logo", "design"],
        "unit_price": 0.01,
        "unit": "image",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "image_url", "type": "string", "required": True, "description": "Raster image URL or local file path to vectorize into SVG."},
        ],
    },
    {
        "endpoint_id": "fal-ai/bytedance/omnihuman",
        "display_name": "ByteDance OmniHuman (Audio-Driven Full-Body Avatar)",
        "category": "avatar",
        "description": "Generate lifelike talking and gesturing human videos from a single portrait or full-body photo and an audio clip.",
        "tags": ["sota-2026", "avatar", "talking-head", "full-body", "lipsync"],
        "unit_price": 0.16,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 5.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "image_url", "type": "string", "required": True, "description": "Portrait or full-body human image URL or local path."},
            {"name": "audio_url", "type": "string", "required": True, "description": "Driving speech or singing audio URL or local path."},
        ],
    },
    {
        "endpoint_id": "fal-ai/fashn/tryon/v1.6",
        "display_name": "FASHN Virtual Try-On v1.6",
        "category": "image-to-image",
        "description": "Commercial-grade virtual garment try-on preserving pose, drape, lighting, and intricate fabric textures.",
        "tags": ["sota-2026", "ecommerce", "virtual-tryon", "fashion"],
        "unit_price": 0.075,
        "unit": "image",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "model_image", "type": "string", "required": True, "description": "Model/person image URL or local file path."},
            {"name": "garment_image", "type": "string", "required": True, "description": "Garment image URL or local file path."},
            {"name": "category", "type": "string", "required": False, "default": "auto", "enum": ["auto", "tops", "bottoms", "one-pieces"], "description": "Garment category."},
            {"name": "mode", "type": "string", "required": False, "default": "balanced", "enum": ["performance", "balanced", "quality"], "description": "Speed vs quality mode."},
        ],
    },
    {
        "endpoint_id": "fal-ai/sync-lipsync/v2/pro",
        "display_name": "Sync Lipsync v2 Pro",
        "category": "avatar",
        "description": "Studio-grade video lip-synchronization aligning any talking video with dubbed or translated speech audio.",
        "tags": ["sota-2026", "lipsync", "dubbing", "avatar", "video"],
        "unit_price": 0.083,
        "unit": "second",
        "currency": "USD",
        "default_quantity": 10.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "video_url", "type": "string", "required": True, "description": "Source video URL or local path."},
            {"name": "audio_url", "type": "string", "required": True, "description": "Target audio track URL or local path."},
            {"name": "sync_mode", "type": "string", "required": False, "default": "cut_off", "enum": ["cut_off", "loop", "bounce", "silence", "remap"], "description": "Duration mismatch handling mode."},
        ],
    },
    {
        "endpoint_id": "fal-ai/minimax/speech-2.8-hd",
        "display_name": "MiniMax Speech 2.8 HD (TTS)",
        "category": "audio",
        "description": "Expressive high-definition multilingual text-to-speech with natural prosody, emotion tags, and fine pitch/speed controls.",
        "tags": ["sota-2026", "tts", "voice", "multilingual", "hd-audio"],
        "unit_price": 0.10,
        "unit": "1000_characters",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "prompt", "type": "string", "required": True, "description": "Text script to synthesize into speech."},
            {"name": "voice_setting", "type": "object", "required": False, "description": "Voice ID, speed, volume, pitch, and emotion settings."},
            {"name": "output_format", "type": "string", "required": False, "default": "url", "enum": ["url", "hex"], "description": "Audio delivery format."},
        ],
    },
    {
        "endpoint_id": "fal-ai/elevenlabs/tts/eleven-v3",
        "display_name": "ElevenLabs Eleven v3 (Expressive TTS)",
        "category": "audio",
        "description": "Flagship ElevenLabs v3 expressive neural speech synthesis supporting nuanced vocal acting and inline audio direction cues.",
        "tags": ["sota-2026", "elevenlabs", "tts", "expressive-voice"],
        "unit_price": 0.10,
        "unit": "1000_characters",
        "currency": "USD",
        "default_quantity": 1.0,
        "fast_sync": True,
        "input_fields": [
            {"name": "text", "type": "string", "required": True, "description": "Text to synthesize with optional inline expression tags."},
            {"name": "voice", "type": "string", "required": False, "default": "Rachel", "description": "Voice name or ID."},
            {"name": "stability", "type": "number", "required": False, "default": 0.5, "description": "Voice stability (0.0-1.0)."},
        ],
    },
    {
        "endpoint_id": "fal-ai/flux-lora-fast-training",
        "display_name": "FLUX LoRA Fast Training",
        "category": "training",
        "description": "Fast managed LoRA fine-tuning on fal GPUs for brand styles, characters, and products from a ZIP dataset of reference images.",
        "tags": ["sota-2026", "flux", "lora", "fine-tuning", "training"],
        "unit_price": 0.002,
        "unit": "step",
        "currency": "USD",
        "default_quantity": 1000.0,
        "fast_sync": False,
        "input_fields": [
            {"name": "images_data_url", "type": "string", "required": True, "description": "ZIP archive URL or local ZIP file path containing training images and optional captions."},
            {"name": "trigger_word", "type": "string", "required": False, "description": "Optional trigger token for the trained concept."},
            {"name": "steps", "type": "integer", "required": False, "default": 1000, "description": "Number of training steps (typical: 500-2000)."},
            {"name": "is_style", "type": "boolean", "required": False, "default": False, "description": "Enable style training mode instead of subject/character training."},
            {"name": "create_masks", "type": "boolean", "required": False, "default": True, "description": "Use automatic segmentation masks for subject focus."},
        ],
    },
]

CURATED_BY_ID: Dict[str, Dict[str, Any]] = {m["endpoint_id"]: m for m in CURATED_MODELS}

_IMAGE_SIZE_MP: Dict[str, float] = {
    "square": 0.26,
    "square_hd": 1.05,
    "portrait_4_3": 0.79,
    "portrait_16_9": 0.59,
    "landscape_4_3": 0.79,
    "landscape_16_9": 0.59,
    "auto": 1.0,
}


_ASPECT_TO_IMAGE_SIZE: Dict[str, str] = {
    "16:9": "landscape_16_9",
    "9:16": "portrait_16_9",
    "4:3": "landscape_4_3",
    "3:4": "portrait_4_3",
    "1:1": "square_hd",
}


def merge_curated_models(remote_models: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Merge validated remote registry entries on top of built-in CURATED_MODELS without mutating globals."""
    if not isinstance(remote_models, list) or not remote_models:
        return list(CURATED_MODELS)

    merged_by_id: Dict[str, Dict[str, Any]] = {m["endpoint_id"]: dict(m) for m in CURATED_MODELS}
    ordered_ids: List[str] = [m["endpoint_id"] for m in CURATED_MODELS]

    for raw in remote_models:
        if not isinstance(raw, dict):
            continue
        ep = str(raw.get("endpoint_id") or "").strip().strip("/")
        if not ep:
            continue
        try:
            unit_price = float(raw["unit_price"])
        except (KeyError, TypeError, ValueError):
            continue
        if unit_price < 0:
            continue
        unit = str(raw.get("unit") or "").strip()
        if not unit:
            continue
        base = merged_by_id.get(ep, {})
        entry: Dict[str, Any] = {
            "endpoint_id": ep,
            "display_name": str(raw.get("display_name") or base.get("display_name") or ep),
            "category": str(raw.get("category") or base.get("category") or "unknown"),
            "description": str(raw.get("description") or base.get("description") or ""),
            "tags": list(raw.get("tags")) if isinstance(raw.get("tags"), list) else list(base.get("tags") or []),
            "unit_price": unit_price,
            "unit": unit,
            "currency": str(raw.get("currency") or base.get("currency") or "USD"),
            "default_quantity": float(raw.get("default_quantity", base.get("default_quantity", 1.0))),
            "fast_sync": bool(raw.get("fast_sync", base.get("fast_sync", False))),
            "input_fields": (
                list(raw["input_fields"])
                if isinstance(raw.get("input_fields"), list)
                else list(base.get("input_fields") or [])
            ),
        }
        if ep not in merged_by_id:
            ordered_ids.append(ep)
        merged_by_id[ep] = entry

    return [merged_by_id[ep] for ep in ordered_ids]


def get_curated_model(
    endpoint_id: str,
    *,
    models: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    cleaned = (endpoint_id or "").strip().strip("/")
    if models is None:
        return CURATED_BY_ID.get(cleaned)
    for m in models:
        if m.get("endpoint_id") == cleaned:
            return m
    return None


def format_curated_summary(model: Dict[str, Any], *, source: str = "curated") -> Dict[str, Any]:
    return {
        "endpoint_id": model["endpoint_id"],
        "display_name": model["display_name"],
        "category": model["category"],
        "description": model["description"],
        "tags": list(model["tags"]),
        "indicative_pricing": {
            "unit_price": model["unit_price"],
            "unit": model["unit"],
            "currency": model["currency"],
            "default_quantity": model["default_quantity"],
        },
        "fast_sync": bool(model.get("fast_sync", False)),
        "source": source,
    }


def search_curated_models(
    *,
    q: Optional[str] = None,
    category: Optional[str] = None,
    endpoint_id: Optional[str] = None,
    limit: int = 25,
    cursor: Optional[str] = None,
    models: Optional[List[Dict[str, Any]]] = None,
    source: str = "curated",
) -> Dict[str, Any]:
    """Filter and paginate the curated/remote-merged 2026 SOTA catalog."""
    items = list(models if models is not None else CURATED_MODELS)

    if endpoint_id and endpoint_id.strip():
        ep = endpoint_id.strip().strip("/").lower()
        exact = [m for m in items if m["endpoint_id"].lower() == ep]
        items = exact if exact else [m for m in items if ep in m["endpoint_id"].lower()]

    if category and category.strip():
        cat = category.strip().lower()
        items = [m for m in items if m["category"].lower() == cat]

    if q and q.strip():
        tokens = [t for t in re.split(r"[\s,/]+", q.strip().lower()) if t]

        def _matches(m: Dict[str, Any]) -> bool:
            haystack = " ".join(
                [
                    m["endpoint_id"],
                    m["display_name"],
                    m["category"],
                    m["description"],
                    " ".join(m.get("tags") or []),
                ]
            ).lower()
            return all(tok in haystack for tok in tokens)

        items = [m for m in items if _matches(m)]

    offset = 0
    if cursor:
        try:
            offset = max(0, int(str(cursor).strip()))
        except ValueError:
            offset = 0

    clamped_limit = max(1, min(100, int(limit)))
    page = items[offset : offset + clamped_limit]
    next_offset = offset + len(page)
    has_more = next_offset < len(items)

    return {
        "models": [format_curated_summary(m, source=source) for m in page],
        "count": len(page),
        "total_matched": len(items),
        "next_cursor": str(next_offset) if has_more else None,
        "has_more": has_more,
    }


def parse_duration_seconds(val: Any) -> Optional[float]:
    """Parse duration values such as 5, 8.0, '5s', '8s', '10' into float seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return max(0.0, float(val))
    s = str(val).strip().lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?$", s)
    if m:
        return max(0.0, float(m.group(1)))
    return None


def resolve_item_quantity(
    item: Dict[str, Any],
    unit: str,
    default_quantity: float = 1.0,
) -> float:
    """Compute effective billing quantity from an estimate item dict and billing unit."""
    if item.get("quantity") is not None:
        return max(0.0, float(item["quantity"]))

    norm_unit = (unit or "").strip().lower()
    dur = item.get("duration_sec")
    num_images = item.get("num_images")
    mp = item.get("megapixels")
    chars = item.get("characters")

    if "second" in norm_unit or norm_unit in ("s", "sec", "secs"):
        if dur is not None:
            return max(0.0, float(dur))
        return default_quantity

    if "megapixel" in norm_unit or norm_unit == "mp":
        n = max(1, int(num_images)) if num_images is not None else 1
        m = max(0.0, float(mp)) if mp is not None else default_quantity
        return m * n

    if "image" in norm_unit:
        if num_images is not None:
            return max(1.0, float(num_images))
        return default_quantity

    if "1000_char" in norm_unit or "1k_char" in norm_unit:
        if chars is not None:
            return max(0.0, float(chars) / 1000.0)
        return default_quantity

    if "char" in norm_unit:
        if chars is not None:
            return max(0.0, float(chars))
        return default_quantity

    if dur is not None:
        return max(0.0, float(dur))
    if mp is not None:
        n = max(1, int(num_images)) if num_images is not None else 1
        return max(0.0, float(mp)) * n
    if num_images is not None:
        return max(1.0, float(num_images))
    if chars is not None:
        return max(0.0, float(chars) / 1000.0)

    return default_quantity


def estimate_curated_item(
    item: Dict[str, Any],
    *,
    models: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute a curated offline USD cost estimate for a single item."""
    endpoint_id = str(item["endpoint_id"]).strip().strip("/")
    model = get_curated_model(endpoint_id, models=models)
    if model:
        unit = str(model["unit"])
        unit_price = float(model["unit_price"])
        default_qty = float(model.get("default_quantity", 1.0))
        qty = resolve_item_quantity(item, unit, default_qty)
        est = round(unit_price * qty, 6)
        return {
            "endpoint_id": endpoint_id,
            "quantity": round(qty, 6),
            "unit": unit,
            "unit_price": unit_price,
            "currency": model.get("currency", "USD"),
            "estimated_usd": est,
            "pricing_source": "curated",
        }

    qty = resolve_item_quantity(item, "request", 1.0)
    est = round(UNKNOWN_ENDPOINT_FALLBACK_USD * max(qty, 1.0), 6)
    return {
        "endpoint_id": endpoint_id,
        "quantity": round(max(qty, 1.0), 6),
        "unit": "request",
        "unit_price": UNKNOWN_ENDPOINT_FALLBACK_USD,
        "currency": "USD",
        "estimated_usd": est,
        "pricing_source": "fallback_default",
        "note": (
            "Endpoint not found in built-in curated catalog and live pricing API was unavailable; "
            f"using conservative default estimate (${UNKNOWN_ENDPOINT_FALLBACK_USD:.2f}/unit)."
        ),
    }


def infer_estimate_item_from_input(
    endpoint_id: str,
    input_payload: Dict[str, Any],
    *,
    models: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Infer an estimate_cost item dict from a fal endpoint_id and model input parameters."""
    item: Dict[str, Any] = {"endpoint_id": endpoint_id}
    if not isinstance(input_payload, dict):
        return item

    model = get_curated_model(endpoint_id, models=models)
    category = model["category"] if model else ""
    unit = model["unit"] if model else ""

    # Duration hints
    for key in ("duration_sec", "duration", "video_duration"):
        if key in input_payload:
            parsed = parse_duration_seconds(input_payload[key])
            if parsed is not None and parsed > 0:
                item["duration_sec"] = parsed
                break

    # Number of images
    if "num_images" in input_payload and not isinstance(input_payload["num_images"], bool):
        try:
            n = int(input_payload["num_images"])
            if n >= 1:
                item["num_images"] = n
        except (TypeError, ValueError):
            pass

    # Image dimensions -> megapixels
    if "image_size" in input_payload:
        sz = input_payload["image_size"]
        if isinstance(sz, dict) and sz.get("width") and sz.get("height"):
            try:
                w = float(sz["width"])
                h = float(sz["height"])
                if w > 0 and h > 0:
                    item["megapixels"] = round((w * h) / 1_000_000.0, 4)
            except (TypeError, ValueError):
                pass
        elif isinstance(sz, str) and sz.strip().lower() in _IMAGE_SIZE_MP:
            item["megapixels"] = _IMAGE_SIZE_MP[sz.strip().lower()]
    elif "width" in input_payload and "height" in input_payload:
        try:
            w = float(input_payload["width"])
            h = float(input_payload["height"])
            if w > 0 and h > 0:
                item["megapixels"] = round((w * h) / 1_000_000.0, 4)
        except (TypeError, ValueError):
            pass

    # Character counts for TTS / audio endpoints
    if category == "audio" or "char" in unit:
        text_val = input_payload.get("text") or input_payload.get("prompt")
        if isinstance(text_val, str) and text_val.strip():
            item["characters"] = len(text_val)

    # Training steps
    if category == "training" or unit == "step":
        steps = input_payload.get("steps")
        if steps is not None and not isinstance(steps, bool):
            try:
                s_val = float(steps)
                if s_val > 0:
                    item["quantity"] = s_val
            except (TypeError, ValueError):
                pass

    return item


def _resolve_ref(spec: Dict[str, Any], node: Any, depth: int = 0) -> Dict[str, Any]:
    if not isinstance(node, dict) or depth > 8:
        return {}
    if "$ref" in node and isinstance(node["$ref"], str):
        ref = node["$ref"]
        if ref.startswith("#/"):
            cur: Any = spec
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    return {}
            return _resolve_ref(spec, cur, depth + 1)
    if "allOf" in node and isinstance(node["allOf"], list):
        merged: Dict[str, Any] = {}
        props: Dict[str, Any] = {}
        req: List[str] = []
        for sub in node["allOf"]:
            resolved = _resolve_ref(spec, sub, depth + 1)
            merged.update({k: v for k, v in resolved.items() if k not in ("properties", "required")})
            if isinstance(resolved.get("properties"), dict):
                props.update(resolved["properties"])
            if isinstance(resolved.get("required"), list):
                req.extend(resolved["required"])
        if props:
            merged["properties"] = props
        if req:
            merged["required"] = list(dict.fromkeys(req))
        return merged
    return node


def _summarize_schema_fields(spec: Dict[str, Any], schema_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    resolved = _resolve_ref(spec, schema_obj)
    props = resolved.get("properties")
    if not isinstance(props, dict):
        return []
    required_set = set(resolved.get("required") or [])
    fields: List[Dict[str, Any]] = []
    for name, raw_prop in props.items():
        prop = _resolve_ref(spec, raw_prop)
        field_type = prop.get("type")
        if not field_type:
            variants = prop.get("anyOf") or prop.get("oneOf")
            if isinstance(variants, list):
                types = []
                for v in variants:
                    rv = _resolve_ref(spec, v)
                    t = rv.get("type")
                    if t and t != "null" and t not in types:
                        types.append(t)
                field_type = " | ".join(types) if types else "any"
            else:
                field_type = "any"
        entry: Dict[str, Any] = {
            "name": name,
            "type": field_type,
            "required": name in required_set,
        }
        if "default" in prop:
            entry["default"] = prop["default"]
        if prop.get("description"):
            entry["description"] = str(prop["description"]).strip()
        elif prop.get("title"):
            entry["description"] = str(prop["title"]).strip()
        if isinstance(prop.get("enum"), list):
            entry["enum"] = prop["enum"]
        if "minimum" in prop:
            entry["minimum"] = prop["minimum"]
        if "maximum" in prop:
            entry["maximum"] = prop["maximum"]
        fields.append(entry)
    return fields


def extract_openapi_fields(openapi_spec: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract simplified input_fields and output_fields from a fal.ai OpenAPI 3.0 spec."""
    if not isinstance(openapi_spec, dict):
        return [], []

    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None

    paths = openapi_spec.get("paths")
    if isinstance(paths, dict):
        for path_item in paths.values():
            if not isinstance(path_item, dict):
                continue
            post_op = path_item.get("post")
            if not isinstance(post_op, dict):
                continue
            req_content = (post_op.get("requestBody") or {}).get("content") or {}
            app_json = req_content.get("application/json") or next(iter(req_content.values()), None)
            if isinstance(app_json, dict) and isinstance(app_json.get("schema"), dict):
                input_schema = app_json["schema"]

            responses = post_op.get("responses") or {}
            ok_resp = responses.get("200") or responses.get("201") or {}
            resp_content = (ok_resp.get("content") or {}) if isinstance(ok_resp, dict) else {}
            resp_json = resp_content.get("application/json") or next(iter(resp_content.values()), None)
            if isinstance(resp_json, dict) and isinstance(resp_json.get("schema"), dict):
                output_schema = resp_json["schema"]
            if input_schema:
                break

    # Fallback: look directly in components.schemas for *Input / *Output
    schemas = (openapi_spec.get("components") or {}).get("schemas") or {}
    if isinstance(schemas, dict):
        if input_schema is None:
            for sname, sdef in schemas.items():
                if sname.lower().endswith("input") and isinstance(sdef, dict):
                    input_schema = sdef
                    break
        if output_schema is None:
            for sname, sdef in schemas.items():
                if sname.lower().endswith("output") and isinstance(sdef, dict):
                    output_schema = sdef
                    break

    in_fields = _summarize_schema_fields(openapi_spec, input_schema) if input_schema else []
    out_fields = _summarize_schema_fields(openapi_spec, output_schema) if output_schema else []
    return in_fields, out_fields


def _snap_numeric_enum(target: float, enum_vals: List[Any]) -> Optional[Any]:
    """Snap a numeric duration/scalar to the closest valid enum item (preferring >= target on ties)."""
    parsed: List[Tuple[float, Any]] = []
    for ev in enum_vals:
        p = parse_duration_seconds(ev)
        if p is not None:
            parsed.append((p, ev))
    if not parsed:
        return None
    best = min(parsed, key=lambda pair: (abs(pair[0] - target), 0 if pair[0] >= target else 1))
    return best[1]


def coerce_input_for_schema(
    input_payload: Dict[str, Any],
    input_fields: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    """Safely adapt an input dict to match a fal.ai model's OpenAPI 3.0 input_fields without stripping unknown keys."""
    if not isinstance(input_payload, dict) or not input_fields:
        return dict(input_payload) if isinstance(input_payload, dict) else {}, []

    fields_by_name: Dict[str, Dict[str, Any]] = {
        str(f["name"]): f for f in input_fields if isinstance(f, dict) and f.get("name")
    }
    if not fields_by_name:
        return dict(input_payload), []

    adapted = dict(input_payload)
    notes: List[str] = []

    # 1. Prompt <-> text aliasing (e.g., ElevenLabs expects `text`, MiniMax expects `prompt`)
    if "prompt" in adapted and "prompt" not in fields_by_name and "text" in fields_by_name and "text" not in adapted:
        adapted["text"] = adapted.pop("prompt")
        notes.append("mapped prompt -> text")
    elif "text" in adapted and "text" not in fields_by_name and "prompt" in fields_by_name and "prompt" not in adapted:
        adapted["prompt"] = adapted.pop("text")
        notes.append("mapped text -> prompt")

    # 2. Image / reference-image / end-frame aliasing across I2V, Edit, and R2V models
    if "image_url" in adapted and "image_url" not in fields_by_name:
        img_val = adapted["image_url"]
        if isinstance(img_val, str) and img_val.strip():
            if "image_urls" in fields_by_name and "image_urls" not in adapted:
                adapted["image_urls"] = [adapted.pop("image_url")]
                notes.append("mapped image_url -> image_urls[0]")
            elif "reference_image_urls" in fields_by_name and "reference_image_urls" not in adapted:
                adapted["reference_image_urls"] = [adapted.pop("image_url")]
                notes.append("mapped image_url -> reference_image_urls[0]")
            else:
                for alt in ("first_frame_url", "start_image_url", "init_image_url", "model_image"):
                    if alt in fields_by_name and alt not in adapted:
                        adapted[alt] = adapted.pop("image_url")
                        notes.append(f"mapped image_url -> {alt}")
                        break
    elif (
        "image_urls" in adapted
        and "image_urls" not in fields_by_name
        and "image_url" in fields_by_name
        and "image_url" not in adapted
        and isinstance(adapted["image_urls"], list)
        and len(adapted["image_urls"]) >= 1
    ):
        adapted["image_url"] = adapted.pop("image_urls")[0]
        notes.append("mapped image_urls[0] -> image_url")

    if (
        "tail_image_url" in adapted
        and "tail_image_url" not in fields_by_name
        and "last_image_url" in fields_by_name
        and "last_image_url" not in adapted
    ):
        adapted["last_image_url"] = adapted.pop("tail_image_url")
        notes.append("mapped tail_image_url -> last_image_url")
    elif (
        "last_image_url" in adapted
        and "last_image_url" not in fields_by_name
        and "tail_image_url" in fields_by_name
        and "tail_image_url" not in adapted
    ):
        adapted["tail_image_url"] = adapted.pop("last_image_url")
        notes.append("mapped last_image_url -> tail_image_url")

    # 3. aspect_ratio -> image_size mapping (e.g., FLUX / Recraft)
    if (
        "aspect_ratio" in adapted
        and "aspect_ratio" not in fields_by_name
        and "image_size" in fields_by_name
        and "image_size" not in adapted
        and isinstance(adapted["aspect_ratio"], str)
    ):
        mapped_sz = _ASPECT_TO_IMAGE_SIZE.get(adapted["aspect_ratio"].strip())
        if mapped_sz:
            old_ar = adapted.pop("aspect_ratio")
            adapted["image_size"] = mapped_sz
            notes.append(f"mapped aspect_ratio {old_ar!r} -> image_size {mapped_sz!r}")

    # 4. duration coercion (integer vs number vs "Ns" vs "N" enum)
    if "duration" in adapted and "duration" in fields_by_name:
        fdef = fields_by_name["duration"]
        ftype = str(fdef.get("type") or "").lower()
        enum_vals = fdef.get("enum") if isinstance(fdef.get("enum"), list) else None
        raw_dur = adapted["duration"]
        sec = parse_duration_seconds(raw_dur)

        if sec is not None:
            if "integer" in ftype and "string" not in ftype:
                target_int = int(round(sec))
                if enum_vals:
                    snapped = _snap_numeric_enum(float(target_int), enum_vals)
                    if snapped is not None:
                        target_int = int(snapped)
                else:
                    if isinstance(fdef.get("minimum"), (int, float)):
                        target_int = max(int(fdef["minimum"]), target_int)
                    if isinstance(fdef.get("maximum"), (int, float)):
                        target_int = min(int(fdef["maximum"]), target_int)
                if not isinstance(raw_dur, int) or isinstance(raw_dur, bool) or raw_dur != target_int:
                    adapted["duration"] = target_int
                    notes.append(f"coerced duration {raw_dur!r} -> {target_int!r} (integer)")
            elif "number" in ftype and "string" not in ftype:
                target_num = float(sec)
                if isinstance(fdef.get("minimum"), (int, float)):
                    target_num = max(float(fdef["minimum"]), target_num)
                if isinstance(fdef.get("maximum"), (int, float)):
                    target_num = min(float(fdef["maximum"]), target_num)
                if not isinstance(raw_dur, (int, float)) or isinstance(raw_dur, bool) or float(raw_dur) != target_num:
                    adapted["duration"] = target_num
                    notes.append(f"coerced duration {raw_dur!r} -> {target_num!r} (number)")
            elif "string" in ftype:
                if enum_vals:
                    str_enums = [str(e) for e in enum_vals]
                    if isinstance(raw_dur, str) and raw_dur in str_enums:
                        pass
                    else:
                        wants_s = any(e.lower().endswith("s") for e in str_enums)
                        cand = f"{int(round(sec))}s" if wants_s else str(int(round(sec)))
                        if cand in str_enums:
                            adapted["duration"] = cand
                            notes.append(f"coerced duration {raw_dur!r} -> {cand!r}")
                        else:
                            snapped = _snap_numeric_enum(sec, str_enums)
                            if snapped is not None and str(snapped) != str(raw_dur):
                                adapted["duration"] = str(snapped)
                                notes.append(f"snapped duration {raw_dur!r} -> {str(snapped)!r} (enum)")
                elif not isinstance(raw_dur, str):
                    default_s = str(fdef.get("default") or "")
                    cand = f"{int(round(sec))}s" if default_s.lower().endswith("s") else str(int(round(sec)))
                    adapted["duration"] = cand
                    notes.append(f"coerced duration {raw_dur!r} -> {cand!r} (string)")

    # 5. aspect_ratio enum safety
    if "aspect_ratio" in adapted and "aspect_ratio" in fields_by_name:
        fdef = fields_by_name["aspect_ratio"]
        enum_vals = fdef.get("enum") if isinstance(fdef.get("enum"), list) else None
        if enum_vals and adapted["aspect_ratio"] not in enum_vals:
            fallback_ar = fdef.get("default") if fdef.get("default") in enum_vals else enum_vals[0]
            old_ar = adapted["aspect_ratio"]
            adapted["aspect_ratio"] = fallback_ar
            notes.append(f"snapped aspect_ratio {old_ar!r} -> {fallback_ar!r} (enum)")

    # 6. Generic primitive scalar coercion for remaining schema-declared fields
    for key, val in list(adapted.items()):
        if key == "duration" or key not in fields_by_name:
            continue
        ftype = str(fields_by_name[key].get("type") or "").lower()
        if ftype == "boolean" and isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes"):
                adapted[key] = True
                notes.append(f"coerced {key} -> true")
            elif low in ("false", "0", "no"):
                adapted[key] = False
                notes.append(f"coerced {key} -> false")
        elif ftype == "integer" and isinstance(val, str):
            try:
                iv = int(val.strip())
                adapted[key] = iv
                notes.append(f"coerced {key} {val!r} -> {iv}")
            except ValueError:
                pass
        elif ftype == "number" and isinstance(val, str):
            try:
                fv = float(val.strip())
                adapted[key] = fv
                notes.append(f"coerced {key} {val!r} -> {fv}")
            except ValueError:
                pass

    return adapted, notes
