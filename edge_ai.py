import tensorflow as tf
import numpy as np
import cv2

interpreter = tf.lite.Interpreter(model_path="model/mobilenet_v2.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

image = cv2.imread("images/test.jpg")
image = cv2.resize(image, (224, 224))
image = image.astype(np.float32) / 255.0
image = np.expand_dims(image, axis=0)

interpreter.set_tensor(input_details[0]['index'], image)
interpreter.invoke()

output_data = interpreter.get_tensor(output_details[0]['index'])
print("Predicted Class Index:", np.argmax(output_data))
