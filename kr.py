from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    # Legacy loader for Keras 2.x .h5 models (compatible with this rice model).
    from tf_keras.models import load_model
except ImportError as exc:
    raise ImportError(
        "Missing dependency 'tf-keras'. Install with: pip install tf-keras==2.21.0"
    ) from exc

np.set_printoptions(suppress=True)

model = load_model("model/rice.h5", compile=False)

class_names = Path("model/rice.txt").read_text(encoding="utf-8").splitlines()

data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

image = Image.open("C:/Users/tam/Desktop/Data/lua/Tungro/TUNGRO4_007.jpg").convert("RGB")

size = (224, 224)
image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

image_array = np.asarray(image)

normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

data[0] = normalized_image_array

prediction = model.predict(data)
index = np.argmax(prediction)
class_name = class_names[index]
confidence_score = prediction[0][index]

print("Class:", class_name[2:] if len(class_name) > 2 else class_name, end="")
print("Confidence Score:", confidence_score)
