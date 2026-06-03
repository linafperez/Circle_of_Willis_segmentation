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

    // Masked tubular response threshold
      double tubularResponseMaskedPercentile; // Percentile computed only inside the blood-compatible non-bone mask.

    // Seeded region growing parameters
      double regionGrowingSeedPercentile; // Percentile of enhanced response used to select high-confidence seeds.
      unsigned int regionGrowingMaximumNumberOfSeeds; // Maximum number of seeds selected automatically.
      double regionGrowingMinimumSeedDistanceInVoxels; // Minimum distance allowed between selected seeds. 

    // CTA strict seed selection parameters
      double seedBoneIntensityThreshold; // Minimum normalized CTA intensity considered as bone during seed selection.
      unsigned int seedBoneMaskDilationRadius; // Dilation radius used to exclude bone around seed candidates.

    // CTA candidate component filtering parameters
      unsigned int candidateMinimumComponentSize; // Minimum connected component size preserved in the CTA candidate mask.
      unsigned int candidateMaximumComponentSize; // Maximum connected component size preserved in the CTA candidate mask.
      bool removeCandidateBorderComponents; // Remove candidate components touching the crop border.

    // CTA Circle of Willis anatomical support mask parameters
      bool useCoWAnatomicalSupportMask; // Restrict CTA seed selection and region growing to a central anatomical support mask.
      double cowSupportRadiusXFraction; // Fraction of image size used as anatomical support radius along X.
      double cowSupportRadiusYFraction; // Fraction of image size used as anatomical support radius along Y.
      double cowSupportRadiusZFraction; // Fraction of image size used as anatomical support radius along Z.
      double cowSupportCenterXFraction; // Fractional X coordinate of the anatomical support center.
      double cowSupportCenterYFraction; // Fractional Y coordinate of the anatomical support center.
      double cowSupportCenterZFraction; // Fractional Z coordinate of the anatomical support center.

  // Postprocessing parameters
    // Bone removal from final mask
      bool postprocessingBoneRemovalEnabled; // Enable removal of bone-compatible voxels from the final CTA mask.
    
    // Final connected component filtering
      unsigned int postprocessingMinimumComponentSize; // Minimum connected component size preserved after final postprocessing.
    
    // Final morphological refinement
      unsigned int postprocessingClosingRadius; // Radius used for soft morphological closing to reconnect small vessel gaps.
      unsigned int postprocessingOpeningRadius; // Radius used for soft morphological opening to remove tiny isolated structures.
    
    // Internal hole filling
      unsigned int postprocessingHoleFillingRadius; // Radius used to fill small internal holes in segmented vessel regions.
    
    // Final mask smoothing
      unsigned int postprocessingMedianRadius; // Radius used by the binary median filter to smooth the final mask boundaries.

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
    double tubularResponseMaskedPercentileValue,
    double regionGrowingSeedPercentileValue,
    unsigned int regionGrowingMaximumNumberOfSeedsValue,
    double regionGrowingMinimumSeedDistanceInVoxelsValue,
    double seedBoneIntensityThresholdValue,
    unsigned int seedBoneMaskDilationRadiusValue,
    unsigned int candidateMinimumComponentSizeValue,
    unsigned int candidateMaximumComponentSizeValue,
    bool removeCandidateBorderComponentsValue,
    bool useCoWAnatomicalSupportMaskValue,
    double cowSupportRadiusXFractionValue,
    double cowSupportRadiusYFractionValue,
    double cowSupportRadiusZFractionValue,
    double cowSupportCenterXFractionValue,
    double cowSupportCenterYFractionValue,
    double cowSupportCenterZFractionValue,
    bool postprocessingBoneRemovalEnabledValue,
    unsigned int postprocessingMinimumComponentSizeValue,
    unsigned int postprocessingClosingRadiusValue,
    unsigned int postprocessingOpeningRadiusValue,
    unsigned int postprocessingHoleFillingRadiusValue,
    unsigned int postprocessingMedianRadiusValue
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
      tubularResponseMaskedPercentile(tubularResponseMaskedPercentileValue),
      regionGrowingSeedPercentile(regionGrowingSeedPercentileValue),
      regionGrowingMaximumNumberOfSeeds(regionGrowingMaximumNumberOfSeedsValue),
      regionGrowingMinimumSeedDistanceInVoxels(regionGrowingMinimumSeedDistanceInVoxelsValue),
      seedBoneIntensityThreshold(seedBoneIntensityThresholdValue),
      seedBoneMaskDilationRadius(seedBoneMaskDilationRadiusValue),
      candidateMinimumComponentSize(candidateMinimumComponentSizeValue),
      candidateMaximumComponentSize(candidateMaximumComponentSizeValue),
      removeCandidateBorderComponents(removeCandidateBorderComponentsValue),
      useCoWAnatomicalSupportMask(useCoWAnatomicalSupportMaskValue),
      cowSupportRadiusXFraction(cowSupportRadiusXFractionValue),
      cowSupportRadiusYFraction(cowSupportRadiusYFractionValue),
      cowSupportRadiusZFraction(cowSupportRadiusZFractionValue),
      cowSupportCenterXFraction(cowSupportCenterXFractionValue),
      cowSupportCenterYFraction(cowSupportCenterYFractionValue),
      cowSupportCenterZFraction(cowSupportCenterZFractionValue),
      postprocessingBoneRemovalEnabled(postprocessingBoneRemovalEnabledValue),
      postprocessingMinimumComponentSize(postprocessingMinimumComponentSizeValue),
      postprocessingClosingRadius(postprocessingClosingRadiusValue),
      postprocessingOpeningRadius(postprocessingOpeningRadiusValue),
      postprocessingHoleFillingRadius(postprocessingHoleFillingRadiusValue),
      postprocessingMedianRadius(postprocessingMedianRadiusValue)
  {}
};

#endif

