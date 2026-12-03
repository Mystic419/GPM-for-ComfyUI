"""Image input limits for the MOSS folder scanner."""

IMAGE_SIZE_OPTIONS = ("768px", "1024px", "1536px", "2048px", "Original")
DEFAULT_IMAGE_SIZE = "1024px"


def image_size_limit(value):
    if value not in IMAGE_SIZE_OPTIONS:
        raise ValueError(f"Invalid Max Image Size {value!r}; choose 768px, 1024px, 1536px, 2048px, or Original.")
    return None if value == "Original" else int(value[:-2])
