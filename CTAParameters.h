#ifndef CTA_PARAMETERS_H
#define CTA_PARAMETERS_H

// CTA-specific preprocessing and processing configuration
struct CTAParameters
{
  // Preprocessing parameters
    // Fixed intensity windowing
      double windowMinimum; // Minimum input intensity preserved in the selected window.
      double windowMaximum; // Maximum input intensity preserved in the selected window.

    // Normalization
      double normalizedMinimum; // Minimum intensity value assigned after normalization.
      double normalizedMaximum; // Maximum intensity value assigned after normalization.

    // Adaptive noise reduction filter parameters
      unsigned int diffusionIterations; // Number of diffusion iterations.
      double diffusionTimeStep; // Time step of the diffusion process.
      double diffusionConductance; // Conductance parameter of the diffusion filter.

  // Processing parameters
    // Morphological vessel enhancement before Hessian vesselness
      unsigned int topHatRadiusMinimum; // Minimum radius of the structuring element used by white top-hat.
      unsigned int topHatRadiusMaximum; // Maximum radius of the structuring element used by white top-hat.

    // CTA vessel candidate intensity mask
      double vesselCandidateLowerThreshold; // Minimum normalized CTA intensity accepted as possible vessel.
      double vesselCandidateUpperThreshold; // Maximum normalized CTA intensity accepted as possible vessel.

    // CTA bone exclusion mask
      double boneIntensityThreshold; // Minimum normalized CTA intensity considered as bone.
      unsigned int boneMaskDilationRadius; // Radius used to dilate the bone mask before exclusion.

    // Hessian-based vessel enhancement parameters
      double vesselnessSigmaMinimum; // Minimum vessel scale evaluated by the Hessian filter.
      double vesselnessSigmaMaximum; // Maximum vessel scale evaluated by the Hessian filter.
      unsigned int vesselnessNumberOfSigmaSteps; // Number of scales between sigma minimum and maximum.
      double vesselnessAlpha; // Controls sensitivity to plate-like structures.
      double vesselnessBeta; // Controls sensitivity to blob-like structures.
      double vesselnessGamma; // Controls sensitivity to background/noise response.

    // Otsu-based tubular response mask
      double tubularOtsuThresholdScale; // Multiplier applied to the Otsu threshold computed from the enhanced vessel map.

    // Seeded region growing parameters
      double regionGrowingSeedPercentile; // Percentile of enhanced response used to select high-confidence seeds.
      unsigned int regionGrowingMaximumNumberOfSeeds; // Maximum number of seeds selected automatically.
      double regionGrowingMinimumSeedDistanceInVoxels; // Minimum distance allowed between selected seeds. 

    // CTA strict seed selection parameters
      double seedBoneIntensityThreshold; // Minimum normalized CTA intensity considered as bone during seed selection.
      unsigned int seedBoneMaskDilationRadius; // Dilation radius used to exclude bone around seed candidates.

  // Constructor
  CTAParameters(
    double windowMinimumValue,
    double windowMaximumValue,
    double normalizedMinimumValue,
    double normalizedMaximumValue,
    unsigned int diffusionIterationsValue,
    double diffusionTimeStepValue,
    double diffusionConductanceValue,
    unsigned int topHatRadiusMinimumValue,
    unsigned int topHatRadiusMaximumValue,
    double vesselCandidateLowerThresholdValue,
    double vesselCandidateUpperThresholdValue,
    double boneIntensityThresholdValue,
    unsigned int boneMaskDilationRadiusValue,
    double vesselnessSigmaMinimumValue,
    double vesselnessSigmaMaximumValue,
    unsigned int vesselnessNumberOfSigmaStepsValue,
    double vesselnessAlphaValue,
    double vesselnessBetaValue,
    double vesselnessGammaValue,
    double tubularOtsuThresholdScaleValue,
    double regionGrowingSeedPercentileValue,
    unsigned int regionGrowingMaximumNumberOfSeedsValue,
    double regionGrowingMinimumSeedDistanceInVoxelsValue,
    double seedBoneIntensityThresholdValue,
    unsigned int seedBoneMaskDilationRadiusValue
  )
    : windowMinimum(windowMinimumValue),
      windowMaximum(windowMaximumValue),
      normalizedMinimum(normalizedMinimumValue),
      normalizedMaximum(normalizedMaximumValue),
      diffusionIterations(diffusionIterationsValue),
      diffusionTimeStep(diffusionTimeStepValue),
      diffusionConductance(diffusionConductanceValue),
      topHatRadiusMinimum(topHatRadiusMinimumValue),
      topHatRadiusMaximum(topHatRadiusMaximumValue),
      vesselCandidateLowerThreshold(vesselCandidateLowerThresholdValue),
      vesselCandidateUpperThreshold(vesselCandidateUpperThresholdValue),
      boneIntensityThreshold(boneIntensityThresholdValue),
      boneMaskDilationRadius(boneMaskDilationRadiusValue),
      vesselnessSigmaMinimum(vesselnessSigmaMinimumValue),
      vesselnessSigmaMaximum(vesselnessSigmaMaximumValue),
      vesselnessNumberOfSigmaSteps(vesselnessNumberOfSigmaStepsValue),
      vesselnessAlpha(vesselnessAlphaValue),
      vesselnessBeta(vesselnessBetaValue),
      vesselnessGamma(vesselnessGammaValue),
      tubularOtsuThresholdScale(tubularOtsuThresholdScaleValue),
      regionGrowingSeedPercentile(regionGrowingSeedPercentileValue),
      regionGrowingMaximumNumberOfSeeds(regionGrowingMaximumNumberOfSeedsValue),
      regionGrowingMinimumSeedDistanceInVoxels(regionGrowingMinimumSeedDistanceInVoxelsValue),
      seedBoneIntensityThreshold(seedBoneIntensityThresholdValue),
      seedBoneMaskDilationRadius(seedBoneMaskDilationRadiusValue)
  {}
};

#endif

