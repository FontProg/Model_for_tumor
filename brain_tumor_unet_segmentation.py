import os
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
import tensorflow as tf
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import cv2
import numpy as np
from tensorflow.keras import layers, models
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from pycocotools.coco import COCO
from sklearn.metrics import confusion_matrix
import numpy as np
import seaborn as sns
import random

train_dir = '/home/iluchenka_4756/YOLO/sbr-2/train'
val_dir = '/home/iluchenka_4756/YOLO/sbr-2/valid'

train_ann_file = os.path.join(train_dir, '_annotations.coco.json')
val_ann_file = os.path.join(val_dir, '_annotations.coco.json')


train_coco = COCO(train_ann_file)
val_coco = COCO(val_ann_file)

def load_image_and_mask(coco, image_dir, image_id):

    image_info = coco.loadImgs(image_id)[0]
    image_path = os.path.join(image_dir, image_info['file_name'])
    image = Image.open(image_path).convert('RGB')  
    image = np.array(image)


    mask = np.zeros((image_info['height'], image_info['width']), dtype=np.uint8)


    ann_ids = coco.getAnnIds(imgIds=image_id)
    anns = coco.loadAnns(ann_ids)


    for ann in anns:
        mask = np.maximum(mask, coco.annToMask(ann))

    return image, mask


train_img_ids = train_coco.getImgIds()

for i in range(5):
    img_id = train_img_ids[i]
    img, mask = load_image_and_mask(train_coco, train_dir, img_id)
    print(f"Image {i} shape:", img.shape, "Mask shape:", mask.shape)



def plot_images_and_masks(coco, image_dir, num_samples=5):
    img_ids = coco.getImgIds()

    plt.figure(figsize=(12, num_samples * 4))

    for i in range(num_samples):
        img_id = img_ids[i]
        image, mask = load_image_and_mask(coco, image_dir, img_id)

        plt.subplot(num_samples, 2, 2*i + 1)
        plt.imshow(image)
        plt.title(f"Image ID: {img_id}")
        plt.axis('off')

        plt.subplot(num_samples, 2, 2*i + 2)
        plt.imshow(mask, cmap='gray')
        plt.title("Mask")
        plt.axis('off')

    plt.tight_layout()
    plt.show()


plot_images_and_masks(train_coco, train_dir, num_samples=5)




augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.2),
], additional_targets={'mask': 'mask'})

def augment_image_and_mask(image, mask):
    augmented = augmentation(image=image, mask=mask)
    return augmented['image'], augmented['mask']

img_id = train_coco.getImgIds()[0]
image, mask = load_image_and_mask(train_coco, train_dir, img_id)


aug_img, aug_mask = augment_image_and_mask(image, mask)




fig, axes = plt.subplots(2, 2, figsize=(10, 10))
axes[0,0].imshow(image); axes[0,0].set_title('Original Image'); axes[0,0].axis('off')
axes[0,1].imshow(mask, cmap='gray'); axes[0,1].set_title('Original Mask'); axes[0,1].axis('off')
axes[1,0].imshow(aug_img); axes[1,0].set_title('Augmented Image'); axes[1,0].axis('off')
axes[1,1].imshow(aug_mask, cmap='gray'); axes[1,1].set_title('Augmented Mask'); axes[1,1].axis('off')
plt.show()



def preprocess_image_and_mask(image, mask, img_size=(128, 128)):

    if image.ndim == 3 and image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) 

    image = cv2.resize(image, img_size)
    mask = cv2.resize(mask, img_size, interpolation=cv2.INTER_NEAREST)

    image = image / 255.0
    mask = (mask > 0).astype(np.float32)


    image = np.expand_dims(image, axis=-1)
    mask = np.expand_dims(mask, axis=-1)

    return image, mask




def augment_image_and_mask(image, mask):

    augmented = augmentation(image=image, mask=mask)
    return augmented['image'], augmented['mask']

def data_generator(coco, image_dir, batch_size=16, augment_func=None, img_size=(128,128)):
    img_ids = coco.getImgIds()
    n = len(img_ids)
    while True:
        np.random.shuffle(img_ids)
        for i in range(0, n, batch_size):
            batch_ids = img_ids[i:i+batch_size]
            images = []
            masks = []
            for img_id in batch_ids:
                img, mask = load_image_and_mask(coco, image_dir, img_id)
                if augment_func:
                    img, mask = augment_func(img, mask)
                img, mask = preprocess_image_and_mask(img, mask, img_size)
                images.append(img)
                masks.append(mask)
            yield np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)



def build_unet(input_shape=(128, 128, 1)):
    inputs = layers.Input(input_shape)

    # --- Encoder ---
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = layers.Conv2D(512, 3, activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, 3, activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # --- Bottleneck ---
    c5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(c5)

    # --- Decoder ---
    u6 = layers.UpSampling2D((2, 2))(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, 3, activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(512, 3, activation='relu', padding='same')(c6)

    u7 = layers.UpSampling2D((2, 2))(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, 3, activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(256, 3, activation='relu', padding='same')(c7)

    u8 = layers.UpSampling2D((2, 2))(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, 3, activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(128, 3, activation='relu', padding='same')(c8)

    u9 = layers.UpSampling2D((2, 2))(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, 3, activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(64, 3, activation='relu', padding='same')(c9)


    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c9)  # Binary mask

    model = models.Model(inputs=[inputs], outputs=[outputs])
    return model



def iou_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)

def combined_loss(y_true, y_pred):
    dice = dice_loss(y_true, y_pred)
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return 0.6 * dice + 0.4 * bce

initial_learning_rate = 1e-4
optimizer = tf.keras.optimizers.Adam(learning_rate=initial_learning_rate)

model = build_unet(input_shape=(128,128,1))
model.compile(optimizer=optimizer, loss=combined_loss, metrics=[dice_coef, iou_metric, "accuracy"])

train_gen = data_generator(train_coco, train_dir, batch_size=16, augment_func=augment_image_and_mask)
val_gen = data_generator(val_coco, val_dir, batch_size=16, augment_func=None)

steps_per_epoch = len(train_coco.getImgIds()) // 16
validation_steps = len(val_coco.getImgIds()) // 16

imgs, msks = next(train_gen)

for i in range(3):  
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.imshow(imgs[i,...,0], cmap='gray')
    plt.title(f"Image {i}")
    plt.axis('off')
    plt.subplot(1,2,2)
    plt.imshow(msks[i,...,0], cmap='gray')
    plt.title(f"Mask {i}")
    plt.axis('off')
    plt.show()



reduce_lr = ReduceLROnPlateau(
    monitor='val_dice_coef',
    mode='max', 
    patience=6,
    factor=0.5,  
    min_lr=1e-6
)

early_stopping = EarlyStopping(
    monitor='val_dice_coef', 
    patience=15, 
    mode='max',  
    restore_best_weights=True
)

model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_gen,
    validation_steps=validation_steps,
    epochs=100,
    callbacks=[early_stopping, reduce_lr]

)

model.save('unet_brain_tumor_segmentation_V.h5')

test_dir = '/home/iluchenka_4756/YOLO/sbr-2/test'
test_ann_file = os.path.join(test_dir, '_annotations.coco.json')
test_coco = COCO(test_ann_file)

test_img_ids = test_coco.getImgIds()



y_true_all = []
y_pred_all = []

for img_id in test_img_ids:
    img, true_mask = load_image_and_mask(test_coco, test_dir, img_id)
    img_pre, true_mask_pre = preprocess_image_and_mask(img, true_mask, img_size=(128, 128))


    img_input = np.expand_dims(img_pre, axis=0)
    pred_mask = model.predict(img_input)[0, ..., 0]


    pred_bin = (pred_mask > 0.5).astype(np.uint8).flatten()
    true_bin = true_mask_pre[..., 0].astype(np.uint8).flatten()

    y_true_all.extend(true_bin)
    y_pred_all.extend(pred_bin)


conf_matrix = confusion_matrix(y_true_all, y_pred_all)
print("Confusion Matrix:\n", conf_matrix)



sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["No Tumor", "Tumor"], yticklabels=["No Tumor", "Tumor"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


sample_ids = random.sample(test_img_ids, 32)

plt.figure(figsize=(16, 48))

for idx, img_id in enumerate(sample_ids):

    img, true_mask = load_image_and_mask(test_coco, test_dir, img_id)
    img_pre, true_mask_pre = preprocess_image_and_mask(img, true_mask, img_size=(128, 128))


    img_input = np.expand_dims(img_pre, axis=0)
    pred_mask = model.predict(img_input)[0, ..., 0]


    pred_bin = (pred_mask > 0.5).astype(np.float32)


    plt.subplot(32, 3, idx * 3 + 1)
    plt.imshow(img_pre[..., 0], cmap='gray')
    plt.title("Input Image")
    plt.axis('off')

    plt.subplot(32, 3, idx * 3 + 2)
    plt.imshow(true_mask_pre[..., 0], cmap='gray')
    plt.title("Ground Truth")
    plt.axis('off')

    plt.subplot(32, 3, idx * 3 + 3)
    plt.imshow(pred_bin, cmap='gray')
    plt.title("Prediction")
    plt.axis('off')

plt.tight_layout()
plt.show()
А