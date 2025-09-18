'''
Contains the components that define the U-Net architecture for image segmentation
'''

from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, concatenate, Conv2DTranspose, Dropout

# Note: Opted against using regularization as it was not improving performance in initial tests

class EncoderBlock:
    def __init__(self, input_layer, num_filters, dropout_rate):
        self.conv1 = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(input_layer)
        self.conv2 = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(self.conv1)
        self.dropout = Dropout(dropout_rate)(self.conv2)
        self.pool = MaxPooling2D((2, 2))(self.dropout)

class BottleneckBlock:
    def __init__(self, input_layer, num_filters, dropout_rate):
        self.conv1 = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(input_layer)
        self.conv2 = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(self.conv1)
        self.dropout = Dropout(dropout_rate)(self.conv2)

class DecoderBlock:
    def __init__(self, input_layer, skip_connection, num_filters, dropout_rate):
        self.upconv = Conv2DTranspose(num_filters, (2, 2), strides=(2, 2), padding='same')(input_layer)
        self.concat = concatenate([self.upconv, skip_connection])
        self.conv1 = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(self.concat)
        self.conv2 = Conv2D(num_filters, (3, 3), activation='relu', padding='same')(self.conv1)
        self.dropout = Dropout(dropout_rate)(self.conv2)

def unet_model(input_size=(512, 512, 1)):
    inputs = Input(input_size)

    # Encoding - Decreases spatial resolution, increases feature depth
    encoder_block1 = EncoderBlock(inputs, 32, 0.1)
    encoder_block2 = EncoderBlock(encoder_block1.pool, 64, 0.2)
    encoder_block3 = EncoderBlock(encoder_block2.pool, 128, 0.3)
    encoder_block4 = EncoderBlock(encoder_block3.pool, 256, 0.4)

    # Bottleneck - Point of highest feature depth (know what something is)
    bottleneck = BottleneckBlock(encoder_block4.pool, 512, 0.5)

    # Decoding - Increases spatial resolution, decreases feature depth (know where something is)
    decoder_block1 = DecoderBlock(bottleneck.dropout, encoder_block4.dropout, 256, 0.4)
    decoder_block2 = DecoderBlock(decoder_block1.dropout, encoder_block3.dropout, 128, 0.3)
    decoder_block3 = DecoderBlock(decoder_block2.dropout, encoder_block2.dropout, 64, 0.2)
    decoder_block4 = DecoderBlock(decoder_block3.dropout, encoder_block1.dropout, 32, 0.1)

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(decoder_block4.dropout)
    model = Model(inputs=[inputs], outputs=[outputs])
    return model


