# Exploratory UAV adaptation — fixed before adaptation evaluation

The joint-stage12-run evaluation is complete and retained under joint_stage. It showed enhanced-model UAV75 F1 of0.1245, DeepCrack F1 of0.8207 and CFD F1 of0.3020. A large non-concrete background response and annotation-domain mismatch limit target transfer. These test outcomes have been inspected; this additional stage is explicitly exploratory and is not a new untouched test claim.

Exactly one additional matched adaptation stage is performed for all four models and all3 seeds. Start each from its joint-stage validation-selected weights. Use only original50 UAV75 training images for300 updates (20 epochs x15 updates), batch4, native192px crops,0.6 positive-anchor probability. Convert inputs to grayscale luminance replicated into3 channels consistently during training, validation and inference. Use AdamW lr0.0002, weight decay0.0001 and no restart search. Objective: positive-weighted BCE with positive weight2 plus image-wise soft Tversky with FP coefficient0.7 and FN coefficient0.3. Enhanced auxiliary weight remains0.3.

Checkpoint/threshold selection uses only the10 original UAV75 validation images, every5 epochs. Threshold grid0.05–0.95 step0.05 plus0.975 and0.99. The same selected threshold is applied to every collection. There is no mask dilation, hand-drawn ROI, color-based test mask, connected-component removal or test-tuned parameter.

All12 adaptation checkpoints are locked before any adaptation test inference. Every model and seed is reported. Only one adaptation recipe is run; poor outcomes are retained. Prior joint results and the rationale for this exploratory extension remain in the manuscript. New independent UAV data would be required to confirm any post-inspection adaptation result.
