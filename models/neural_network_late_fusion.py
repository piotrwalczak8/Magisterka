import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    BatchNormalization,
    Concatenate
)


def build_nn_late_fusion_model(
    description_dim=384,
    metadata_dim=384,
    tabular_dim=None
):
    """
    Late-fusion neural network combining:

    1. SBERT description embedding
    2. SBERT metadata + people embedding
    3. Feature-engineered tabular representation

    Each representation is processed by a separate branch.
    The branch outputs are then concatenated and passed through
    fusion layers for final binary classification.
    """

    if tabular_dim is None:
        raise ValueError(
            "tabular_dim must be provided."
        )

    # ==========================================================
    # INPUTS
    # ==========================================================

    description_input = Input(
        shape=(description_dim,),
        name="description_embedding"
    )

    metadata_input = Input(
        shape=(metadata_dim,),
        name="metadata_embedding"
    )

    tabular_input = Input(
        shape=(tabular_dim,),
        name="tabular_features"
    )

    # ==========================================================
    # DESCRIPTION BRANCH
    # ==========================================================

    description_branch = Dense(
        128,
        activation="relu",
        name="description_dense"
    )(description_input)

    description_branch = BatchNormalization(
        name="description_bn"
    )(description_branch)

    description_branch = Dropout(
        0.30,
        name="description_dropout"
    )(description_branch)

    description_branch = Dense(
        64,
        activation="relu",
        name="description_projection"
    )(description_branch)

    # ==========================================================
    # METADATA BRANCH
    # ==========================================================

    metadata_branch = Dense(
        128,
        activation="relu",
        name="metadata_dense"
    )(metadata_input)

    metadata_branch = BatchNormalization(
        name="metadata_bn"
    )(metadata_branch)

    metadata_branch = Dropout(
        0.30,
        name="metadata_dropout"
    )(metadata_branch)

    metadata_branch = Dense(
        64,
        activation="relu",
        name="metadata_projection"
    )(metadata_branch)

    # ==========================================================
    # TABULAR BRANCH
    # ==========================================================

    tabular_branch = Dense(
        128,
        activation="relu",
        name="tabular_dense"
    )(tabular_input)

    tabular_branch = BatchNormalization(
        name="tabular_bn"
    )(tabular_branch)

    tabular_branch = Dropout(
        0.30,
        name="tabular_dropout"
    )(tabular_branch)

    tabular_branch = Dense(
        64,
        activation="relu",
        name="tabular_projection"
    )(tabular_branch)

    # ==========================================================
    # LATE FUSION
    # ==========================================================

    fused = Concatenate(
        name="late_fusion"
    )([
        description_branch,
        metadata_branch,
        tabular_branch
    ])

    # ==========================================================
    # FUSION CLASSIFIER
    # ==========================================================

    fused = Dense(
        128,
        activation="relu",
        name="fusion_dense_1"
    )(fused)

    fused = BatchNormalization(
        name="fusion_bn"
    )(fused)

    fused = Dropout(
        0.40,
        name="fusion_dropout"
    )(fused)

    fused = Dense(
        64,
        activation="relu",
        name="fusion_dense_2"
    )(fused)

    fused = Dropout(
        0.30,
        name="fusion_dropout_2"
    )(fused)

    # ==========================================================
    # OUTPUT
    # ==========================================================

    output = Dense(
        1,
        activation="sigmoid",
        name="output"
    )(fused)

    # ==========================================================
    # MODEL
    # ==========================================================

    model = Model(
        inputs=[
            description_input,
            metadata_input,
            tabular_input
        ],
        outputs=output,
        name="NN_Late_Fusion"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model