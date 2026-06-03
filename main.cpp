#include <iostream>
#include <string>
#include <vector>

#include "CTAParameters.h"
#include "MRAParameters.h"
#include "CTAProcessor.h"
#include "MRAProcessor.h"

// General operations functions
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
std::string buildRoiMetadataFileName(const std::string& imageFileName, const std::string& roiMetadataFolder);
std::string buildOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
TImage::Pointer cutImage(TImage::Pointer inputImage, const std::string& roiMetadataFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

// Main function
int main()
{
  // Dataset root folder
  const std::string datasetRoot = "test";

  // -----------------------------------------------------------------------
  // CTA processing block

  const std::string ctaInputImageFolder = datasetRoot + "/raw/CTA";
  const std::string ctaRoiMetadataFolder = datasetRoot + "/roi_metadata/CTA";
  const std::string ctaOutputImageFolder = datasetRoot + "/cropped/CTA";
  const std::string ctaPreprocessedImageFolder = datasetRoot + "/preprocessed/CTA";
  const std::string ctaEnhancedImageFolder = datasetRoot + "/enhanced/CTA";
  const std::string ctaCandidateMaskFolder = datasetRoot + "/candidate_masks/CTA";
  const std::string ctaSeedMaskFolder = datasetRoot + "/seeds/CTA";
  const std::string ctaRegionGrowingMaskFolder = datasetRoot + "/region_growing_masks/CTA";
  const std::string ctaFinalMaskFolder = datasetRoot + "/final_masks/CTA";

  /*std::vector<std::string> ctaImageFiles = listImageFiles(ctaInputImageFolder);

  for (const std::string& imageFileName : ctaImageFiles)
  {
    std::string roiMetadataFileName = buildRoiMetadataFileName(imageFileName, ctaRoiMetadataFolder);
    std::string outputImageFileName = buildOutputFileName(imageFileName, ctaOutputImageFolder);

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer croppedImage = cutImage(inputImage, roiMetadataFileName);

    writeImage(croppedImage, outputImageFileName);
  }*/

  // Set pipeline parameters
  CTAParameters ctaParameters(
    // Preprocessing parameters
      // Fixed intensity windowing
        0.0, // windowMinimum
        600.0, // windowMaximum
      // Normalization
        0.0, // normalizedMinimum
        1.0, // normalizedMaximum
      // Adaptive noise reduction filter parameters
        5, // diffusionIterations
        0.02, // diffusionTimeStep
        0.7, // diffusionConductance

    // Processing parameters
      // Morphological vessel enhancement before Hessian vesselness
        1, // topHatRadiusMinimum
        3, // topHatRadiusMaximum
      // CTA vessel candidate intensity mask
        0.08, // vesselCandidateLowerThreshold
        0.88, // vesselCandidateUpperThreshold
      // CTA bone exclusion mask
        0.72, // boneIntensityThreshold
        2, // boneMaskDilationRadius
      // Hessian-based vessel enhancement parameters
        0.20, // vesselnessSigmaMinimum
        1.6, // vesselnessSigmaMaximum
        8, // vesselnessNumberOfSigmaSteps
        0.5, // vesselnessAlpha
        0.5, // vesselnessBeta
        0.5, // vesselnessGamma
      // Otsu-based tubular response mask
        0.65, // tubularOtsuThresholdScale
      // Masked tubular response threshold
        82.0, // tubularResponseMaskedPercentile
      // Seeded region growing parameters
        95.0, // regionGrowingSeedPercentile
        200, // regionGrowingMaximumNumberOfSeeds
        4.0, // regionGrowingMinimumSeedDistanceInVoxels
      // Strict seed selection parameters
        0.70, // seedBoneIntensityThreshold
        3, // seedBoneMaskDilationRadius
      // Candidate component filtering parameters
        1, // candidateMinimumComponentSize
        100000000, // candidateMaximumComponentSize
        false, // removeCandidateBorderComponents
      // Circle of Willis anatomical support mask parameters
        true, // useCoWAnatomicalSupportMask
        0.42, // cowSupportRadiusXFraction
        0.42, // cowSupportRadiusYFraction
        0.32, // cowSupportRadiusZFraction
        0.50, // cowSupportCenterXFraction
        0.50, // cowSupportCenterYFraction
        0.50, // cowSupportCenterZFraction

    // Postprocessing parameters
      // Bone removal from final mask
        true, // postprocessingBoneRemovalEnabled
      // Final connected component filtering
        20, // postprocessingMinimumComponentSize
      // Final morphological refinement
        1, // postprocessingClosingRadius
        0, // postprocessingOpeningRadius
      // Internal hole filling
        1, // postprocessingHoleFillingRadius
      // Final mask smoothing
        0 // postprocessingMedianRadius
  );

  CTAProcessor ctaProcessor(ctaParameters);

  // Preprocess each CTA cropped image
  //ctaProcessor.preprocessImageFolder(ctaOutputImageFolder, ctaPreprocessedImageFolder);

  // Enhance CTA vessels from preprocessed images
  //ctaProcessor.enhanceVesselsImageFolder(ctaPreprocessedImageFolder, ctaEnhancedImageFolder);

  // Create CTA vessel candidate masks using enhanced tubular response and intensity constraints
  ctaProcessor.createVesselCandidateMaskImageFolder(ctaPreprocessedImageFolder, ctaEnhancedImageFolder, ctaCandidateMaskFolder);

  // Segment CTA vessels by seeded region growing inside the candidate mask
  ctaProcessor.segmentVesselsByRegionGrowingImageFolder(ctaPreprocessedImageFolder, ctaEnhancedImageFolder, ctaCandidateMaskFolder, ctaSeedMaskFolder, ctaRegionGrowingMaskFolder);

  // Postprocess CTA region growing masks by removing bone, smoothing and filling small holes
  ctaProcessor.postprocessVesselMaskImageFolder(ctaPreprocessedImageFolder, ctaEnhancedImageFolder, ctaRegionGrowingMaskFolder, ctaFinalMaskFolder);

  /*
  // -----------------------------------------------------------------------
  // CTA ground truth cropping block

  const std::string ctaGroundTruthFolder = datasetRoot + "/ground_truth/CTA";
  const std::string ctaGroundTruthOutputFolder = datasetRoot + "/cropped_ground_truth/CTA";

  std::vector<std::string> ctaGroundTruthFiles = listImageFiles(ctaGroundTruthFolder);

  for (const std::string& imageFileName : ctaGroundTruthFiles)
  {
    std::string roiMetadataFileName = buildRoiMetadataFileName(imageFileName, ctaRoiMetadataFolder);
    std::string outputImageFileName = buildOutputFileName(imageFileName, ctaGroundTruthOutputFolder);

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer croppedImage = cutImage(inputImage, roiMetadataFileName);

    writeImage(croppedImage, outputImageFileName);
  }
*/
  // -----------------------------------------------------------------------
  // MRA processing block

  const std::string mraInputImageFolder = datasetRoot + "/raw/MRA";
  const std::string mraRoiMetadataFolder = datasetRoot + "/roi_metadata/MRA";
  const std::string mraOutputImageFolder = datasetRoot + "/cropped/MRA";
  const std::string mraPreprocessedImageFolder = datasetRoot + "/preprocessed/MRA";
  const std::string mraEnhancedImageFolder = datasetRoot + "/enhanced/MRA";
  const std::string mraCandidateMaskFolder = datasetRoot + "/candidate_masks/MRA";
  const std::string mraSeedMaskFolder = datasetRoot + "/seeds/MRA";
  const std::string mraRegionGrowingMaskFolder = datasetRoot + "/region_growing_masks/MRA";

  /*std::vector<std::string> mraImageFiles = listImageFiles(mraInputImageFolder);

  for (const std::string& imageFileName : mraImageFiles)
  {
    std::string roiMetadataFileName = buildRoiMetadataFileName(imageFileName, mraRoiMetadataFolder);
    std::string outputImageFileName = buildOutputFileName(imageFileName, mraOutputImageFolder);

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer croppedImage = cutImage(inputImage, roiMetadataFileName);

    writeImage(croppedImage, outputImageFileName);
  }*/

  // Set pipeline parameters
  MRAParameters mraParameters(
    // Preprocessing parameters
      // Adaptive sigmoid intensity windowing
        20.0, // windowLowerPercentile
        99.8, // windowUpperPercentile
      // Normalization
        0.0, // normalizedMinimum
        1.0, // normalizedMaximum
      // Adaptive noise reduction filter parameters
        2, // diffusionIterations
        0.018, // diffusionTimeStep
        0.5, // diffusionConductance

    // Processing parameters
      // Hessian-based vessel enhancement parameters
        0.08, // vesselnessSigmaMinimum
        1.4, // vesselnessSigmaMaximum
        12, // vesselnessNumberOfSigmaSteps
        0.5, // vesselnessAlpha
        0.5, // vesselnessBeta
        0.20, // vesselnessGamma
        2.5, // vesselnessContributionWeight
      // MRA vessel candidate intensity mask
        0.02, // vesselCandidateLowerThreshold
        1.00, // vesselCandidateUpperThreshold
      // Otsu-based tubular response mask
        0.20, // tubularOtsuThresholdScale

      // Seeded region growing parameters
        95.0, // regionGrowingSeedPercentile
        200, // regionGrowingMaximumNumberOfSeeds
        4.0 // regionGrowingMinimumSeedDistanceInVoxels
);

  MRAProcessor mraProcessor(mraParameters);

  // Preprocess each MRA cropped image
  //mraProcessor.preprocessImageFolder(mraOutputImageFolder, mraPreprocessedImageFolder);

  // Enhance MRA vessels from preprocessed images
  //mraProcessor.enhanceVesselsImageFolder(mraPreprocessedImageFolder, mraEnhancedImageFolder);

  // Create MRA vessel candidate masks from preprocessed and enhanced images
  //mraProcessor.createVesselCandidateMaskImageFolder(mraPreprocessedImageFolder, mraEnhancedImageFolder, mraCandidateMaskFolder);

  // Segment MRA vessels by seeded region growing inside the candidate mask
  //mraProcessor.segmentVesselsByRegionGrowingImageFolder(mraPreprocessedImageFolder, mraEnhancedImageFolder, mraCandidateMaskFolder, mraSeedMaskFolder, mraRegionGrowingMaskFolder);

/*
  // -----------------------------------------------------------------------
  // MRA ground truth cropping block

  const std::string mraGroundTruthFolder = datasetRoot + "/ground_truth/MRA";
  const std::string mraGroundTruthOutputFolder = datasetRoot + "/cropped_ground_truth/MRA";

  std::vector<std::string> mraGroundTruthFiles = listImageFiles(mraGroundTruthFolder);

  for (const std::string& imageFileName : mraGroundTruthFiles)
  {
    std::string roiMetadataFileName = buildRoiMetadataFileName(imageFileName, mraRoiMetadataFolder);

    std::string outputImageFileName = buildOutputFileName(imageFileName, mraGroundTruthOutputFolder);

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer croppedImage = cutImage(inputImage, roiMetadataFileName);

    writeImage(croppedImage, outputImageFileName);
  }
*/
  return 0;
}

// eof - main.cpp