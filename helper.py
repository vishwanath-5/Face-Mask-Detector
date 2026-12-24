import cv2
import numpy as np
import pickle

model = pickle.load(open('model.pkl', 'rb'))

def predict(image):
#   image = cv2.imread(image)
  image = np.asarray(bytearray(image.read()), dtype=np.uint8)
  image = cv2.imdecode(image, cv2.IMREAD_COLOR)
  image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  image = cv2.resize(image, (128, 128))
  image = image/255.0
  image = np.reshape(image, [1, 128, 128, 3])
  prediction = model.predict(image)
  pred_label = np.argmax(prediction)
  return pred_label