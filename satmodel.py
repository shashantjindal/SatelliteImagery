!pip install patchify

import os,random
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Model
import tensorflow as tf
import keras.losses
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import to_categorical
from keras.layers import Input,Conv2D,MaxPooling2D, Conv2DTranspose,Dropout,concatenate

from PIL import Image
from patchify import patchify

image_patch_size = 256
dire = '/content/drive/MyDrive/DUBAI/dataset'
image_dataset = []
mask_dataset = []
for tile_id in range(1,8):
    for image_id in range(1,20):
        image = cv2.imread(f'{dire}/Tile {tile_id}/images/image_part_00{image_id}.jpg',1)
        mask = cv2.imread(f'{dire}/Tile {tile_id}/masks/image_part_00{image_id}.png',1)

        if image is not None:

            size_x = (image.shape[1]//image_patch_size)*image_patch_size
            size_y = (image.shape[0]//image_patch_size)*image_patch_size

            image = Image.fromarray(image)
            image = image.crop((0,0,size_x,size_y))
            image = np.array(image)
            patched_images = patchify(image,(image_patch_size,image_patch_size,3),step = image_patch_size)

            for i in range(patched_images.shape[0]):
                for j in range(patched_images.shape[1]):
                    individual_image = patched_images[i,j,:,:]

                    individual_image = MinMaxScaler().fit_transform(individual_image.reshape(-1,individual_image.shape[-1])).reshape(individual_image.shape)
                    individual_image = individual_image[0]

                    image_dataset.append(individual_image)

            mask = cv2.cvtColor(mask,cv2.COLOR_BGR2RGB)
            mask = Image.fromarray(mask)
            mask = mask.crop((0, 0, size_x, size_y))
            mask = np.array(mask)
            patched_masks = patchify(mask, (image_patch_size, image_patch_size, 3), step=image_patch_size)

            for i in range(patched_masks.shape[0]):
                for j in range(patched_masks.shape[1]):

                    individual_mask = patched_masks[i, j, :, :]
                    #individual_mask = MinMaxScaler().fit_transform(individual_mask.reshape(-1, individual_mask.shape[-1])).reshape(individual_mask.shape)
                    individual_mask = individual_mask[0]

                    mask_dataset.append(individual_mask)

# image_patch_size = 256
# directory = '/content/drive/MyDrive/DUBAI/dataset'  # Replace 'your_directory_path' with the path to your directory
# image_dataset = []
# mask_dataset = []

# for root, dirs, files in os.walk(directory):
#     for filename in files:
#         if filename.endswith('.jpg'):  # Filter for image formats you want to load
#             image_path = os.path.join(root, filename)
#             image = cv2.imread(image_path)
#             if image is not None:
#                 size_x = (image.shape[1] // image_patch_size) * image_patch_size
#                 size_y = (image.shape[0] // image_patch_size) * image_patch_size

#                 image = image[0:size_y, 0:size_x]
#                 patched_images = [
#                     image[i:i + image_patch_size, j:j + image_patch_size]
#                     for i in range(0, size_y, image_patch_size)
#                     for j in range(0, size_x, image_patch_size)
#                 ]

#                 for individual_image in patched_images:
#                     individual_image = cv2.normalize(individual_image, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
#                     image_dataset.append(individual_image)
#             else:
#                 print(f"Unable to read image: {filename}")
#         elif filename.endswith('.png'):

#             mask_path = os.path.join(root, filename)
#             mask = cv2.imread(mask_path)

#             size_x = (mask.shape[1] // image_patch_size) * image_patch_size
#             size_y = (mask.shape[0] // image_patch_size) * image_patch_size
#             if mask is not None:
#                 mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
#                 mask = mask[0:size_y, 0:size_x]
#                 patched_masks = [
#                     mask[i:i + image_patch_size, j:j + image_patch_size]
#                     for i in range(0, size_y, image_patch_size)
#                     for j in range(0, size_x, image_patch_size)
#                 ]

#                 for m in patched_masks:
#                   mask_dataset.append(m)
#             else:
#                 print(f"Unable to read mask: {filename}")

# image_dataset = np.array(image_dataset)
# mask_dataset = np.array(mask_dataset)

image_dataset = np.array(image_dataset)
mask_dataset = np.array(mask_dataset)
print(image_dataset.shape)

image_dataset = image_dataset[:500]
mask_dataset = mask_dataset[:500]
print(mask_dataset.shape)

random_image_id = random.randint(0,len(image_dataset))

plt.figure(figsize=(14,8))
plt.subplot(121)
plt.imshow(image_dataset[random_image_id])
plt.subplot(122)
plt.imshow(mask_dataset[random_image_id])

import json
file_path = f'{dire}/classes.json'

# Open the JSON file and load its contents
with open(file_path, 'r') as json_file:
    data = json.load(json_file)['classes']

# Now 'data' contains the content of the JSON file
# This will output the content of the JSON file

# Construct a color-to-value mapping from the JSON data
color_to_value = {d['color']: d['label'] for d in data}

def rgb_to_hex(rgb):
    # Ensure each color component is within the valid range [0, 255]
    r, g, b = [max(0, min(255, int(x))) for x in rgb]
    return '#{:02X}{:02X}{:02X}'.format(r, g, b)

# Assuming mask_dataset contains a list of images (RGB format)

# Function to convert RGB image dataset to label dataset
def convert_images_to_labels(image_dataset):
    # Define color classes as NumPy arrays
    class_building = np.array([60, 16, 152], dtype=np.uint8)
    class_land = np.array([132, 41, 246], dtype=np.uint8)
    class_road = np.array([110, 193, 228], dtype=np.uint8)
    class_vegetation = np.array([254, 221, 58], dtype=np.uint8)
    class_water = np.array([226, 169, 41], dtype=np.uint8)
    class_unlabeled = np.array([155, 155, 155], dtype=np.uint8)

    # Map colors to labels using a dictionary
    color_to_label = {
        tuple(class_water): 0,
        tuple(class_land): 1,
        tuple(class_road): 2,
        tuple(class_building): 3,
        tuple(class_vegetation): 4,
        tuple(class_unlabeled): 5
    }

    # Convert each image in the dataset to labels
    label_dataset = []
    for image in image_dataset:
        # Create an array to store labels
        label_segment = np.zeros(image.shape[:-1], dtype=np.uint8)

        # Iterate over color-to-label mapping and assign labels using vectorized comparison
        for color, label_val in color_to_label.items():
            mask = np.all(image == color, axis=-1)
            label_segment[mask] = label_val

        label_dataset.append(label_segment)

    return label_dataset

# Usage example:
# Convert mask_dataset (list of images) to label_dataset (list of label images)
label_dataset = convert_images_to_labels(mask_dataset)
label_dataset = np.array(label_dataset)

random_image_id = random.randint(0,len(image_dataset))

plt.figure(figsize=(14,8))
plt.subplot(121)
plt.imshow(mask_dataset[random_image_id])
plt.subplot(122)
plt.imshow(label_dataset[random_image_id])

labels_catagorical_dataset = to_categorical(label_dataset,num_classes = len(color_to_value)) #one hot encoding
X_train,X_test ,y_train,y_test = train_test_split(image_dataset,labels_catagorical_dataset,test_size=0.2,random_state=100)

def multi_Unet_model(num_classes,image_height=256,image_width=256,image_channels=3):
    inputs  = Input((image_height,image_width,image_channels))

    source_inputs = inputs

    c1 = Conv2D(filters = 16,kernel_size = (3,3),activation="relu",kernel_initializer="he_normal",padding="same")(source_inputs)
    c1 = Dropout(rate=0.2)(c1) #Dropout 20% of the data from c1
    c1 = Conv2D(16,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c1)
    p1 = MaxPooling2D((2,2))(c1)

    c2 = Conv2D(32,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(p1)
    c2 = Dropout(rate=0.2)(c2) #Dropout 20% of the data from c1
    c2 = Conv2D(32,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c2)
    p2 = MaxPooling2D((2,2))(c2)

    c3 = Conv2D(64,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(p2)
    c3 = Dropout(rate=0.2)(c3) #Dropout 20% of the data from c1
    c3 = Conv2D(64,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c3)
    p3 = MaxPooling2D((2,2))(c3)

    c4 = Conv2D(128,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(p3)
    c4 = Dropout(rate=0.2)(c4) #Dropout 20% of the data from c1
    c4 = Conv2D(128,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c4)
    p4 = MaxPooling2D((2,2))(c4)

    c5 = Conv2D(256,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(p4)
    c5 = Dropout(rate=0.2)(c5) #Dropout 20% of the data from c1
    c5 = Conv2D(256,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c5)

    u6 = Conv2DTranspose(128,(2,2),strides=(2,2),padding="same")(c5)
    u6 = concatenate([u6,c4])
    c6 = Conv2D(128,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(u6)
    c6 = Dropout(0.2)(c6)
    c6 = Conv2D(128,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c6)

    u7 = Conv2DTranspose(64,(2,2),strides=(2,2),padding="same")(c6)
    u7 = concatenate([u7,c3])
    c7 = Conv2D(64,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(u7)
    c7 = Dropout(0.2)(c7)
    c7 = Conv2D(64,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c7)


    u8 = Conv2DTranspose(32,(2,2),strides=(2,2),padding="same")(c7)
    u8 = concatenate([u8,c2])
    c8 = Conv2D(32,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(u8)
    c8 = Dropout(0.2)(c8)
    c8 = Conv2D(32,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c8)

    u9 = Conv2DTranspose(16,(2,2),strides=(2,2),padding="same")(c8)
    u9 = concatenate([u9,c1],axis=3)#NOTE axis changed
    c9 = Conv2D(16,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(u9)
    c9 = Dropout(0.2)(c9)
    c9 = Conv2D(16,(3,3),activation="relu",kernel_initializer="he_normal",padding="same")(c9)

    outputs = Conv2D(num_classes,(1,1),activation="softmax")(c9)
    model = Model(inputs =[inputs],outputs=[outputs])

    return model

def convolution_block(inputs, num_filters):
    x = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(inputs)
    x = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(x)
    return x
def sharpening_layer(inputs):
    # Define a sharpening kernel/filter
    kernel = tf.constant([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=tf.float32)
    kernel = tf.reshape(kernel, [3, 3, 1, 1])  # Reshape to match Conv2D filters
    sharpened = Conv2D(filters=1, kernel_size=(3, 3), strides=(1, 1), padding='same', use_bias=False, trainable=False)(inputs)
    sharpened = tf.nn.conv2d(inputs, kernel, strides=[1, 1, 1, 1], padding='SAME')
    return sharpened

def W_Net(input_shape=(256, 256, 3), num_classes=1):

    inputs = Input(input_shape)

    # Sharpen the input image
    sharpened_input = sharpening_layer(inputs)
    enhanced_input = concatenate([inputs, sharpened_input], axis=3)

    c1 = convolution_block(enhanced_input, 16)
    p1 = MaxPooling2D((2, 2))(c1)
    # Encoder
    conv1 = convolution_block(inputs, 32)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = convolution_block(pool1, 64)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

    conv3 = convolution_block(pool2, 128)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    # Decoder with W-shaped skip connections
    up4 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(conv3)
    merge4 = concatenate([conv2, up4], axis=3)
    conv4 = convolution_block(merge4, 64)

    up5 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(conv4)
    merge5 = concatenate([conv1, up5], axis=3)
    conv5 = convolution_block(merge5, 32)

    # Output layer
    outputs = Conv2D(num_classes, (1, 1), activation='softmax')(conv5)
    model = Model(inputs=inputs, outputs=outputs)

    return model

# # Create the W-Net model
# model = W_Net()
# model.summary()

def jaccard_coef(y_true,y_pred):
    y_true_flat = tf.keras.backend.flatten(y_true)
    y_pred_flat = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_flat*y_pred_flat)
    final_coef_value = (intersection +1.0)/(tf.keras.backend.sum(y_true_flat)+tf.keras.backend.sum(y_pred_flat)-intersection+1.0)
    return final_coef_value

model = multi_Unet_model(len(color_to_value),image_patch_size,image_patch_size,3)
metrics = ["accuracy",jaccard_coef]
model.compile(optimizer="adam",loss=keras.losses.CategoricalCrossentropy() ,metrics=metrics)

model_history = model.fit(X_train,y_train,batch_size=16,verbose=1,epochs=10,validation_data=(X_test,y_test),shuffle=False)

y_pred = model.predict(X_test)
y_pred_label = np.argmax(y_pred,axis=3)
y_test_argmax = np.argmax(y_test,axis=3)

#Comparing Results
test_image_number = random.randint(0,len(y_pred_label))

test_image = X_test[test_image_number]
ground_truth_image = y_test_argmax[test_image_number]

test_image_input = np.expand_dims(test_image,0)
predication = model.predict(test_image_input)
predicted_image = np.argmax(predication,axis=3)

predicted_image = predicted_image[0,:,:]

plt.figure(figsize=(14,8))
plt.subplot(231)
plt.title("Original Image")
plt.imshow(test_image)

plt.subplot(232)
plt.title("Original Masked Image")
plt.imshow(ground_truth_image)

plt.subplot(233)
plt.title("Predicted Masked Image")
plt.imshow(predicted_image)

predicted_image.shape

# Encode the NumPy array as an image
retval, buffer = cv2.imencode('.png', ground_truth_image)
if retval:
    # Decode the image from the buffer
    ground_truth_image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)  # Change flag depending on the image type

retval, buffer = cv2.imencode('.png', predicted_image)
if retval:
    # Decode the image from the buffer
    predicted_image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)  # Change flag depending on the image type

import cv2
import numpy as np

# Read the two images
image1 = ground_truth_image
image2 = predicted_image


# Convert images to grayscale for comparison
gray_image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
gray_image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

# Compute absolute difference between the two images
diff = cv2.absdiff(gray_image1, gray_image2)

# Apply a threshold to highlight changes
threshold = 0.01  # You can adjust this threshold value as needed
_, thresholded_diff = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

plt.figure(figsize=(14,8))
plt.subplot(231)
plt.title("Change Image")
plt.imshow(thresholded_diff)



model.save("Model_satellite_segmentation.h5")



