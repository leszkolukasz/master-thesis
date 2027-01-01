# Thesis: Unpaired Image-to-Image Translation for Parameter Estimation in Plastid Crystalline Structures

## Short description

The goal of the PLB project is to learn a regressor that predicts some underlying parameters of object depicted on image.
In our case those are images done using transmission electron microscopy (TEM) of prolamellar body (PLB).

We consider the following scenario:
- we have lots of true data without true labels;
- we have a few true data samples (< 20) with manually determined "true" labels;
- we can create unlimited synthetic samples for which we know true labels.

The problem is that those synthetic samples do not look like real sample. Thus the goal
is to apply unpaired image-to-image translation between the true data and synthetic data domains.

Then we can (synth-to-real):

1) Generate synthetic samples for which we know true labels.
2) Translate them to real domain.
3) Learn regressor on such dataset.

There also exists alternative flow (real-to-synth):

1) Learn regressor on synthetic images.
2) Given real image as input to regressor:
    a) translate it to synthetic domain;
    b) run regressor on it.

The PLB project already tested this approach using CycleGAN and obtained good results.

My goal is to extend this approach by using more modern generative models such as: diffusion, normalizing flows,
flow matching, Schrodinger bridges.

To be more precise, the scope of my master's thesis does not include the regressor training itself, its inclusion
is optional and up to me. My goal is to find a way to translate synthetic to real images to produce the most
"realistic" images. The choice of this measure of realism is also to be part of my thesis though PLB project
already proposes some FID/KID-like measures as a starting point.

## Formal description

This thesis focuses on unpaired image-to-image translation for solving inverse problems under synthetic-to-real domain shift.

In collaboration with the Plastid Nanomorphology Group from the Faculty of Biology and the Biological and Chemical Research Centre (CNBCh) at the University of Warsaw, we identified a key dataset of transmission electron microscopy (TEM) images of plant plastids concerning diamond-type crystalline structures within plastid prolamellar bodies.

The available data consists of: (1) a large library of unlabeled experimental TEM images for unpaired domain translation, (2) a small set of real TEM images expert-annotated for final model evaluation, and (3) a synthetic generation pipeline capable of producing labeled images with precise ground-truth parameters.

In preliminary work, we utilized the SPIRE simulator [1] to generate synthetic TEM images of the crystal lattice with user-defined parameters. We developed a method based on a CycleGAN [2] variant to generate domain-bridging images (hereafter termed hyperrealistic images) that retain exact synthetic ground-truth parameters, while exhibiting the visual characteristics of experimental images. In visual discrimination tasks, non-expert evaluators achieved near-chance accuracy (~50%), whereas three domain expert biologists achieved accuracies ranging between 70% and 74%. The ultimate goal of the project is to train a regression network on hyperrealistic images that generalizes effectively to accurately estimate structural parameters on real experimental images.

The focus of this thesis within the project will be evaluating alternative methods for the unpaired inverse problem stage of the domain-bridging pipeline. Candidate methods currently under consideration include cycle-preserving diffusions, flows and Schrödinger bridges [3-5]. The study will incorporate and evaluate at least two modern generative frameworks against the established CycleGAN baseline.

The new methods will be compared with CycleGANs on the crystal lattice images, as well as on benchmark datasets standard to unpaired inverse problems. For the microscopy domain, generated image quality across alternative architectures will be evaluated through structured discrimination trials with domain experts.

In summary, from a biological standpoint, the project will provide a better understanding of how the nanostructure of thylakoid membranes affects cellular function. From a computer science standpoint, the project develops methods fusing synthetic and real data through advanced generative techniques and employs machine learning for the analysis of high-resolution electron microscopy imaging.

1. Hain, Tobias M., Michał Bykowski, Matthias Saba, Myfanwy E. Evans, Gerd E. Schröder-Turk, and Łucja Kowalewska. 2022. “SPIRE-a Software Tool for Bicontinuous Phase Recognition: Application for Plastid Cubic Membranes.” Plant Physiology 188 (1): 81–96.
2. Zhu, Jun-Yan, Taesung Park, Phillip Isola, and Alexei A. Efros. 2017. “Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks.” In 2017 IEEE International Conference on Computer Vision (ICCV), 2242–51. IEEE.
3. Xu, Sihan, Ziqiao Ma, Yidong Huang, Honglak Lee, and Joyce Chai. 2023. “CycleNet: Rethinking Cycle Consistency in Text-Guided Diffusion for Image Manipulation.” In Advances in Neural Information Processing Systems, 36:10359–84.
4. De Bortoli, Valentin, Iryna Korshunova, Andriy Mnih, and Arnaud Doucet. 2024. “Schrödinger Bridge Flow for Unpaired Data Translation.” In The Thirty-Eighth Annual Conference on Neural Information Processing Systems.
5. Sun, Wanjie, and Zhenzhong Chen. 2024. “Learning Many-to-Many Mapping for Unpaired Real-World Image Super-Resolution and Downscaling.” IEEE Transactions on Pattern Analysis and Machine Intelligence 46 (12): 9874–89.

# GRANA Project

GRANA (Bukat et al., 2025) automates measurements of grana, the stacks of flattened thylakoids visible in TEM images of chloroplasts. One network segments individual grana, a second estimates their orientation so that the layers can be aligned horizontally, and a third estimates the stacking repeat distance (SRD), the spacing between successive layers. Dividing the stack height measured from the aligned mask by the SRD gives an estimate of the number of thylakoids in the stack.

The **SRD estimator** was the direct precursor to the PLB project. With only 339 annotated grana available, the team first trained the network on synthetic stripes whose spacing was known by construction. They then added Gaussian noise while leaving a few rectangular regions clean so that the network could learn to identify where the spacing was still readable. Later stages used real granum masks to give the synthetic patterns realistic outlines, followed by fine-tuning on annotated TEM data.

GRANA used hand-designed augmentations throughout the synthetic training stages. It needed no image-to-image translation model because the team could generate the relevant signal directly and teach the network to recover it under progressively harder conditions.

# PLB Project

The PLB project asks how much of a three-dimensional membrane structure we can infer from a single TEM image of a thin section. In dark-grown seedlings, plastids called etioplasts contain prolamellar bodies (PLBs). Their membranes form a periodic network that separates two interwoven aqueous channels. For the diamond-type structures studied here, an expert can fit a simulated SPIRE projection [1] to a micrograph by adjusting the unit-cell size, the relative volumes of the channels, and the viewing direction.

SPIRE lets us run this process in reverse. We choose the parameters and project the resulting structure through the thickness of a virtual section. This gives us exact labels for every synthetic image. In preliminary experiments, adding noise to these projections as in GRANA failed to reproduce the appearance of experimental PLBs well enough for reliable parameter estimation.

## Unpaired image-to-image translation

The team trained a CycleGAN variant [2] on two independently sampled collections of images, one from SPIRE and one from experimental TEM micrographs. No micrograph had to show the same structure at the same orientation and section depth as a particular simulation. This is what makes the training **unpaired**.

One generator translates SPIRE projections into TEM-like images. A second learns the reverse mapping. Each discriminator learns to distinguish translated images from genuine examples of its target domain. A cycle-consistency loss penalizes changes that prevent the two generators from reconstructing the starting image after a round trip in either direction.

For regression, we keep the synthetic-to-TEM generator and pair each translated image with the parameters used to generate its original SPIRE projection. The regressor thus receives ordinary supervised training examples even though the translator learned from unpaired images. The small set of expert-annotated TEM images is reserved for final evaluation.

The key question is whether the translated image still depicts the geometry specified by its label. For example, a generator could change the apparent lattice spacing while producing a convincing TEM texture. Cycle consistency encourages reconstruction but cannot guarantee that the visible spacing survives translation. This is why the thesis evaluates both visual realism and parameter estimates on real micrographs.
