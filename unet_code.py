import tensorflow as tf
from keras import Model
from keras.callbacks import TensorBoard
from keras.layers import Layer,LayerNormalization,Conv2D,BatchNormalization,Activation,Dense,GlobalAveragePooling2D,GlobalMaxPooling2D,MaxPooling2D, Dropout, UpSampling2D, concatenate
 
# 定义 U-Net 模型
# def unet(input_size=(64, 64, 1)):
#     inputs = Input(input_size)
    
#     # 编码器部分
#     #64*64
#     conv1 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(inputs)
#     conv1 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv1)
#     pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)
    
#     #16*16
#     conv2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool1)
#     conv2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv2)
#     pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
    
#     #4*4
#     conv3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool2)
#     conv3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv3)
#     pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)
    
#     #中间层
#     conv4 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool3)
#     conv4 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv4)
#     drop4 = Dropout(0.5)(conv4)
    
#     # 中间层
#     # conv5 = Conv2D(1024, 3, activation='relu', padding='same', kernel_initializer='he_normal')(pool4)
#     # conv5 = Conv2D(1024, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv5)
#     # drop5 = Dropout(0.5)(conv5)
    
#     # 解码器部分
#     up6 = Conv2D(512, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(drop4))
#     merge6 = concatenate([conv3, up6], axis=3)
#     conv6 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(merge6)
#     conv6 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv6)
    
#     up7 = Conv2D(256, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(conv6))
#     merge7 = concatenate([conv2, up7], axis=3)
#     conv7 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(merge7)
#     conv7 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv7)
    
#     up8 = Conv2D(128, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(conv7))
#     merge8 = concatenate([conv1, up8], axis=3)
#     conv8 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(merge8)
#     conv8 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv8)
    
#     # up9 = Conv2D(64, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(conv8))
#     # merge9 = concatenate([conv1, up9], axis=3)
#     # conv9 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(merge9)
#     # conv9 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(conv9)
#     # 使用全局平均池化层
#     pool= GlobalAveragePooling2D()(conv8)
#     # 使用全局最大池化层
#     pool= GlobalMaxPooling2D()(conv8)
#     #outputs = Conv2D(1, 1, activation='sigmoid')(conv8)
    
#     model = Model(inputs=inputs, outputs=pool)
    
#     return model
 
# # 创建 U-Net 模型
# model = unet()
# model.summary()



# def ConvBlock(input_layer, filters):
#     conv = Conv2D(filters, 3, activation='relu', padding='same', kernel_initializer='he_normal',data_format='channels_first')(input_layer)
#     conv = Conv2D(filters, 3, activation='relu', padding='same', kernel_initializer='he_normal',data_format='channels_first')(conv)
#     return conv
# class ConvBlock(Layer):
#     def __init__(self, filters):
#         super(ConvBlock, self).__init__()
#         self.filters = filters
#         self.conv1 = Conv2D(filters=filters, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
#         self.conv2 = Conv2D(filters=filters, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')

#     def call(self, inputs):
#         x = self.conv1(inputs)
#         x = self.conv2(x)
#         return x
class Unet64(Layer):
    def __init__(self):
        super(Unet64,self).__init__()
        self.pool = MaxPooling2D(pool_size=(2, 2),data_format='channels_first')
        self.drop4 = Dropout(0.5)
        self.up=UpSampling2D(size=(2, 2),data_format='channels_first')
        self.up6 = Conv2D(256, 2, activation='relu', padding='same', kernel_initializer='he_normal',data_format='channels_first')
        self.up7 = Conv2D(128, 2, activation='relu', padding='same', kernel_initializer='he_normal',data_format='channels_first')  
        self.up8 = Conv2D(64, 2, activation='relu', padding='same', kernel_initializer='he_normal',data_format='channels_first')
        self.conv1_1=Conv2D(filters=64, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv1_2=Conv2D(filters=64, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv2_1=Conv2D(filters=128, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv2_2=Conv2D(filters=128, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv3_1=Conv2D(filters=256, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv3_2=Conv2D(filters=256, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv4_1=Conv2D(filters=512, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv4_2=Conv2D(filters=512, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv8_1=Conv2D(filters=64, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv8_2=Conv2D(filters=64, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv7_1=Conv2D(filters=128, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv7_2=Conv2D(filters=128, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv6_1=Conv2D(filters=256, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')
        self.conv6_2=Conv2D(filters=256, kernel_size=3, activation='relu', padding='same', kernel_initializer='he_normal', data_format='channels_first')

    def call(self,inputs):
        conv1=self.conv1_1(inputs)
        conv1=self.conv1_2(conv1)
        pool1 = self.pool(conv1)
        conv2=self.conv2_1(pool1)
        conv2=self.conv2_2(conv2)
        pool2 = self.pool(conv2)
        conv3=self.conv3_1(pool2)
        conv3=self.conv3_2(conv3)
        pool3 = self.pool(conv3)
        conv4 =self.conv4_1(pool3)
        conv4 =self.conv4_2(conv4)
        drop4 = Dropout(0.5)(conv4)  
        up6 = self.up6(self.up(drop4))
        merge6 = concatenate([conv3, up6], axis=1)
        conv6 =self.conv6_1(merge6)
        conv6=self.conv6_2(conv6)
        up7 = self.up7(self.up(conv6))
        merge7 = concatenate([conv2, up7], axis=1)
        conv7 = self.conv7_1(merge7)
        conv7=self.conv7_2(conv7)
        up8 = self.up8(self.up(conv7))
        merge8 = concatenate([conv1, up8], axis=1)
        conv8 =self.conv8_1(merge8)
        conv8=self.conv8_2(conv8)
        # 使用全局平均池化层
        #avg_pool= GlobalAveragePooling2D()(conv8)
        # 使用全局最大池化层
        pool= GlobalMaxPooling2D()(conv8)
        #outputs = Conv2D(1, 1, activation='sigmoid')(conv8)
        return pool            