#ifndef MRA_PARAMETERS_H
#define MRA_PARAMETERS_H

// MRA-specific preprocessing and processing configuration
struct MRAParameters
{
  // Preprocessing parameters
    // Adaptive sigmoid intensity windowing
      double windowLowerPercentile; // Lower percentile used to estimate the sigmoid window.
      double windowUpperPercentile; // Upper percentile used to estimate the sigmoid window.

    // Normalization
      double normalizedMinimum; // Minimum intensity value assigned after normalization.
      double normalizedMaximum; // Maximum intensity value assigned after normalization.

    // Adaptive noise reduction filter parameters
      unsigned int diffusionIterations; // Number of diffusion iterations.
      double diffusionTimeStep; // Time step of the diffusion process.
      double diffusionConductance; // Conductance parameter of the diffusion filter.

  // Processing parameters
    // Hessian-based vessel enhancement parameters
      double vesselnessSigmaMinimum; // Minimum vessel scale evaluated by the Hessian filter.
      double vesselnessSigmaMaximum; // Maximum vessel scale evaluated by the Hessian filter.
      unsigned int vesselnessNumberOfSigmaSteps; // Number of scales between sigma minimum and maximum.

      double vesselnessAlpha; // Controls sensitivity to plate-like structures.
      double vesselnessBeta; // Controls sensitivity to blob-like structures.
      double vesselnessGamma; // Controls sensitivity to background/noise response.
      double vesselnessContributionWeight; // Weight of the Hessian vesselness response in the hybrid MRA map.

    // MRA vessel candidate intensity mask
      double vesselCandidateLowerThreshold; // Minimum normalized MRA intensity accepted as possible blood signal.
      double vesselCandidateUpperThreshold; // Maximum normalized MRA intensity accepted as possible blood signal.

    // Otsu-based tubular response mask
      double tubularOtsuThresholdScale; // Multiplier applied to the Otsu threshold computed from the enhanced vessel map.

    // Seeded region growing parameters
      double regionGrowingSeedPercentile; // Percentile of enhanced response used to select high-confidence seeds.
      unsigned int regionGrowingMaximumNumberOfSeeds; // Maximum number of seeds selected automatically.
      double regionGrowingMinimumSeedDistanceInVoxels; // Minimum distance allowed between selected seeds.

  // Constructor
  MRAParameters(
    double windowLowerPercentileValue,
    double windowUpperPercentileValue,
    double normalizedMinimumValue,
    double normalizedMaximumValue,
    unsigned int diffusionIterationsValue,
    double diffusionTimeStepValue,
    double diffusionConductanceValue,
    double vesselnessSigmaMinimumValue,
    double vesselnessSigmaMaximumValue,
    unsigned int vesselnessNumberOfSigmaStepsValue,
    double vesselnessAlphaValue,
    double vesselnessBetaValue,
    double vesselnessGammaValue,
    double vesselnessContributionWeightValue,
    double vesselCandidateLowerThresholdValue,
    double vesselCandidateUpperThresholdValue,
    double tubularOtsuThresholdScaleValue,
    double regionGrowingSeedPercentileValue,
    unsigned int regionGrowingMaximumNumberOfSeedsValue,
    double regionGrowingMinimumSeedDistanceInVoxelsValue
  )
    : windowLowerPercentile(windowLowerPercentileValue),
      windowUpperPercentile(windowUpperPercentileValue),
      normalizedMinimum(normalizedMinimumValue),
      normalizedMaximum(normalizedMaximumValue),
      diffusionIterations(diffusionIterationsValue),
      diffusionTimeStep(diffusionTimeStepValue),
      diffusionConductance(diffusionConductanceValue),
      vesselnessSigmaMinimum(vesselnessSigmaMinimumValue),
      vesselnessSigmaMaximum(vesselnessSigmaMaximumValue),
      vesselnessNumberOfSigmaSteps(vesselnessNumberOfSigmaStepsValue),
      vesselnessAlpha(vesselnessAlphaValue),
      vesselnessBeta(vesselnessBetaValue),
      vesselnessGamma(vesselnessGammaValue),
      vesselnessContributionWeight(vesselnessContributionWeightValue),
      vesselCandidateLowerThreshold(vesselCandidateLowerThresholdValue),
      vesselCandidateUpperThreshold(vesselCandidateUpperThresholdValue),
      tubularOtsuThresholdScale(tubularOtsuThresholdScaleValue),
      regionGrowingSeedPercentile(regionGrowingSeedPercentileValue),
      regionGrowingMaximumNumberOfSeeds(regionGrowingMaximumNumberOfSeedsValue),
      regionGrowingMinimumSeedDistanceInVoxels(regionGrowingMinimumSeedDistanceInVoxelsValue)
  {}
};

#endif