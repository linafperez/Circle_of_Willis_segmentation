#include "MRAProcessor.h"

#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <itkHessianToObjectnessMeasureImageFilter.h>
#include <itkMultiScaleHessianBasedMeasureImageFilter.h>
#include <itkRescaleIntensityImageFilter.h>
#include <itkBinaryThresholdImageFilter.h>
#include <itkOtsuThresholdImageFilter.h>
#include <itkMultiplyImageFilter.h>
#include <itkAddImageFilter.h>
#include <itkShiftScaleImageFilter.h>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionConstIteratorWithIndex.h>
#include <itkConnectedThresholdImageFilter.h>

// General operations functions implemented in general_operations.cpp
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

namespace fs = std::filesystem;

// Enhance all preprocessed MRA images using a hybrid intensity-vesselness map
void MRAProcessor::enhanceVesselsImageFolder(
  const std::string& inputImageFolder,
  const std::string& outputImageFolder
)
{
  fs::create_directories(outputImageFolder);

  std::vector<std::string> imageFiles = listImageFiles(inputImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Enhancing MRA vessels with hybrid map: "
              << imageFileName << std::endl;

    TImage::Pointer preprocessedImage = readImage(imageFileName);

    TImage::Pointer vesselnessImage = computeHessianVesselness(
      preprocessedImage
    );

    TImage::Pointer enhancedImage = combinePreprocessedAndVesselness(
      preprocessedImage,
      vesselnessImage
    );

    std::string outputImageFileName = buildEnhancedOutputFileName(
      imageFileName,
      outputImageFolder
    );

    writeImage(enhancedImage, outputImageFileName);
  }
}

// Create MRA vessel candidate masks from preprocessed and enhanced images
void MRAProcessor::createVesselCandidateMaskImageFolder(
  const std::string& preprocessedImageFolder,
  const std::string& enhancedImageFolder,
  const std::string& candidateMaskFolder
)
{
  fs::create_directories(candidateMaskFolder);

  std::vector<std::string> imageFiles = listImageFiles(preprocessedImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    TImage::Pointer preprocessedImage = readImage(imageFileName);

    std::string enhancedImageFileName = buildEnhancedOutputFileName(
      imageFileName,
      enhancedImageFolder
    );

    std::cout << "Creating MRA vessel candidate mask from:" << std::endl;
    std::cout << "  Preprocessed image: " << imageFileName << std::endl;
    std::cout << "  Existing enhanced image: " << enhancedImageFileName << std::endl;

    TImage::Pointer enhancedImage = readImage(enhancedImageFileName);

    TImage::Pointer candidateMask = createVesselCandidateMask(
      preprocessedImage,
      enhancedImage
    );

    std::string outputImageFileName = buildCandidateMaskOutputFileName(
      imageFileName,
      candidateMaskFolder
    );

    writeImage(candidateMask, outputImageFileName);
  }
}

// Segment MRA vessels by seeded region growing
void MRAProcessor::segmentVesselsByRegionGrowingImageFolder(
  const std::string& preprocessedImageFolder,
  const std::string& enhancedImageFolder,
  const std::string& candidateMaskFolder,
  const std::string& seedMaskFolder,
  const std::string& regionGrowingMaskFolder
)
{
  fs::create_directories(seedMaskFolder);
  fs::create_directories(regionGrowingMaskFolder);

  std::vector<std::string> imageFiles = listImageFiles(preprocessedImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Running MRA seeded region growing for: "
              << imageFileName << std::endl;

    std::string enhancedImageFileName = buildEnhancedOutputFileName(
      imageFileName,
      enhancedImageFolder
    );

    std::string candidateMaskFileName = buildCandidateMaskOutputFileName(
      imageFileName,
      candidateMaskFolder
    );

    TImage::Pointer enhancedImage = readImage(enhancedImageFileName);
    TImage::Pointer candidateMask = readImage(candidateMaskFileName);

    std::vector<TImage::IndexType> seeds = selectRegionGrowingSeeds(
      candidateMask,
      enhancedImage
    );

    TImage::Pointer seedMask = createSeedMask(
      candidateMask,
      seeds
    );

    TImage::Pointer regionGrowingMask = createRegionGrowingMaskFromSeeds(
      candidateMask,
      seeds
    );

    std::string seedOutputFileName = buildSeedMaskOutputFileName(
      imageFileName,
      seedMaskFolder
    );

    std::string regionGrowingOutputFileName = buildRegionGrowingMaskOutputFileName(
      imageFileName,
      regionGrowingMaskFolder
    );

    writeImage(seedMask, seedOutputFileName);
    writeImage(regionGrowingMask, regionGrowingOutputFileName);
  }
}

// Rescale image intensities to [0, 1] after vesselness computation
TImage::Pointer MRAProcessor::rescaleEnhancedImage(TImage::Pointer inputImage) const
{
  typedef itk::RescaleIntensityImageFilter<TImage, TImage> TRescaleFilter;

  TRescaleFilter::Pointer rescaleFilter = TRescaleFilter::New();

  rescaleFilter->SetInput(inputImage);
  rescaleFilter->SetOutputMinimum(parameters.normalizedMinimum);
  rescaleFilter->SetOutputMaximum(parameters.normalizedMaximum);

  try
  {
    rescaleFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error rescaling MRA vesselness image." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = rescaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Compute multiscale Hessian-based vesselness
TImage::Pointer MRAProcessor::computeHessianVesselness(TImage::Pointer inputImage) const
{
  typedef itk::HessianToObjectnessMeasureImageFilter<THessianImage, TImage> TObjectnessFilter;
  typedef itk::MultiScaleHessianBasedMeasureImageFilter<TImage, THessianImage, TImage> TMultiScaleVesselnessFilter;

  TObjectnessFilter::Pointer objectnessFilter = TObjectnessFilter::New();

  objectnessFilter->SetBrightObject(true);
  objectnessFilter->SetScaleObjectnessMeasure(false);
  objectnessFilter->SetObjectDimension(1);
  objectnessFilter->SetAlpha(parameters.vesselnessAlpha);
  objectnessFilter->SetBeta(parameters.vesselnessBeta);
  objectnessFilter->SetGamma(parameters.vesselnessGamma);

  TMultiScaleVesselnessFilter::Pointer vesselnessFilter = TMultiScaleVesselnessFilter::New();

  vesselnessFilter->SetInput(inputImage);
  vesselnessFilter->SetHessianToMeasureFilter(objectnessFilter);
  vesselnessFilter->SetSigmaMinimum(parameters.vesselnessSigmaMinimum);
  vesselnessFilter->SetSigmaMaximum(parameters.vesselnessSigmaMaximum);
  vesselnessFilter->SetNumberOfSigmaSteps(parameters.vesselnessNumberOfSigmaSteps);
  vesselnessFilter->SetSigmaStepMethodToLogarithmic();

  try
  {
    vesselnessFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error computing MRA Hessian-based vesselness." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer vesselnessImage = vesselnessFilter->GetOutput();
  vesselnessImage->DisconnectPipeline();

  return rescaleEnhancedImage(vesselnessImage);
}

// Create MRA intensity compatibility mask using normalized blood-compatible range
TImage::Pointer MRAProcessor::createIntensityCompatibilityMask(TImage::Pointer inputImage) const
{
  typedef itk::BinaryThresholdImageFilter<TImage, TImage> TBinaryThresholdFilter;

  TBinaryThresholdFilter::Pointer thresholdFilter = TBinaryThresholdFilter::New();

  thresholdFilter->SetInput(inputImage);
  thresholdFilter->SetLowerThreshold(parameters.vesselCandidateLowerThreshold);
  thresholdFilter->SetUpperThreshold(parameters.vesselCandidateUpperThreshold);
  thresholdFilter->SetInsideValue(1.0);
  thresholdFilter->SetOutsideValue(0.0);

  try
  {
    thresholdFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error creating MRA intensity compatibility mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = thresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Create high tubular response mask using Otsu thresholding over the enhanced vessel map
TImage::Pointer MRAProcessor::createOtsuHighTubularResponseMask(TImage::Pointer inputImage) const
{
  typedef itk::OtsuThresholdImageFilter<TImage, TImage> TOtsuThresholdFilter;
  typedef itk::BinaryThresholdImageFilter<TImage, TImage> TBinaryThresholdFilter;

  TOtsuThresholdFilter::Pointer otsuFilter = TOtsuThresholdFilter::New();

  otsuFilter->SetInput(inputImage);
  otsuFilter->SetInsideValue(0.0);
  otsuFilter->SetOutsideValue(1.0);

  try
  {
    otsuFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error computing Otsu threshold for MRA tubular response mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  double otsuThreshold = otsuFilter->GetThreshold();
  double scaledThreshold = otsuThreshold * parameters.tubularOtsuThresholdScale;

  scaledThreshold = std::clamp(
    scaledThreshold,
    parameters.normalizedMinimum,
    parameters.normalizedMaximum
  );

  TBinaryThresholdFilter::Pointer thresholdFilter = TBinaryThresholdFilter::New();

  thresholdFilter->SetInput(inputImage);
  thresholdFilter->SetLowerThreshold(scaledThreshold);
  thresholdFilter->SetUpperThreshold(parameters.normalizedMaximum);
  thresholdFilter->SetInsideValue(1.0);
  thresholdFilter->SetOutsideValue(0.0);

  try
  {
    thresholdFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error creating MRA high tubular response mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = thresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Multiply two images voxel by voxel
TImage::Pointer MRAProcessor::multiplyImages(
  TImage::Pointer firstImage,
  TImage::Pointer secondImage
) const
{
  typedef itk::MultiplyImageFilter<TImage, TImage, TImage> TMultiplyFilter;

  TMultiplyFilter::Pointer multiplyFilter = TMultiplyFilter::New();

  multiplyFilter->SetInput1(firstImage);
  multiplyFilter->SetInput2(secondImage);

  try
  {
    multiplyFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error multiplying MRA images." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = multiplyFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Scale an image by a constant value
TImage::Pointer MRAProcessor::scaleImageByConstant(
  TImage::Pointer inputImage,
  double scaleValue
) const
{
  typedef itk::ShiftScaleImageFilter<TImage, TImage> TShiftScaleFilter;

  TShiftScaleFilter::Pointer shiftScaleFilter = TShiftScaleFilter::New();

  shiftScaleFilter->SetInput(inputImage);
  shiftScaleFilter->SetShift(0.0);
  shiftScaleFilter->SetScale(scaleValue);

  try
  {
    shiftScaleFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error scaling MRA image by constant." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = shiftScaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Combine MRA preprocessed image with Hessian vesselness response
TImage::Pointer MRAProcessor::combinePreprocessedAndVesselness(
  TImage::Pointer preprocessedImage,
  TImage::Pointer vesselnessImage
) const
{
  typedef itk::AddImageFilter<TImage, TImage, TImage> TAddFilter;

  TImage::Pointer weightedVesselnessImage = scaleImageByConstant(
    vesselnessImage,
    parameters.vesselnessContributionWeight
  );

  TAddFilter::Pointer addFilter = TAddFilter::New();

  addFilter->SetInput1(preprocessedImage);
  addFilter->SetInput2(weightedVesselnessImage);

  try
  {
    addFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error adding MRA preprocessed image and weighted vesselness image." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer combinedImage = addFilter->GetOutput();
  combinedImage->DisconnectPipeline();

  return rescaleEnhancedImage(combinedImage);
}

// Create final MRA vessel candidate mask using tubular response and blood-compatible intensity
TImage::Pointer MRAProcessor::createVesselCandidateMask(
  TImage::Pointer preprocessedImage,
  TImage::Pointer enhancedImage
) const
{
  TImage::Pointer tubularResponseMask = createOtsuHighTubularResponseMask(
    enhancedImage
  );

  TImage::Pointer intensityCompatibilityMask = createIntensityCompatibilityMask(
    preprocessedImage
  );

  TImage::Pointer candidateMask = multiplyImages(
    tubularResponseMask,
    intensityCompatibilityMask
  );

  return candidateMask;
}

// Compute percentile of enhanced values only inside the mask
double MRAProcessor::computeMaskedPercentile(
  TImage::Pointer valueImage,
  TImage::Pointer maskImage,
  double percentile
) const
{
  if (percentile < 0.0 || percentile > 100.0)
  {
    throw std::runtime_error("Percentile must be between 0 and 100.");
  }

  std::vector<double> values;

  TImage::RegionType region = valueImage->GetLargestPossibleRegion();

  itk::ImageRegionConstIterator<TImage> valueIterator(valueImage, region);
  itk::ImageRegionConstIterator<TImage> maskIterator(maskImage, region);

  for (valueIterator.GoToBegin(), maskIterator.GoToBegin();
       !valueIterator.IsAtEnd();
       ++valueIterator, ++maskIterator)
  {
    double maskValue = static_cast<double>(maskIterator.Get());
    double value = static_cast<double>(valueIterator.Get());

    if (maskValue > 0.5 && std::isfinite(value))
    {
      values.push_back(value);
    }
  }

  if (values.empty())
  {
    throw std::runtime_error("Cannot compute percentile: MRA candidate mask is empty.");
  }

  std::sort(values.begin(), values.end());

  double position = (percentile / 100.0) * static_cast<double>(values.size() - 1);
  std::size_t lowerIndex = static_cast<std::size_t>(std::floor(position));
  std::size_t upperIndex = static_cast<std::size_t>(std::ceil(position));

  if (lowerIndex == upperIndex)
  {
    return values[lowerIndex];
  }

  double fraction = position - static_cast<double>(lowerIndex);

  return values[lowerIndex] * (1.0 - fraction) + values[upperIndex] * fraction;
}

// Select high-confidence seeds inside the MRA candidate mask
std::vector<TImage::IndexType> MRAProcessor::selectRegionGrowingSeeds(
  TImage::Pointer candidateMask,
  TImage::Pointer enhancedImage
) const
{
  struct SeedCandidate
  {
    TImage::IndexType index;
    double score;
  };

  std::vector<SeedCandidate> candidates;
  std::vector<TImage::IndexType> seeds;

  double seedThreshold = computeMaskedPercentile(
    enhancedImage,
    candidateMask,
    parameters.regionGrowingSeedPercentile
  );

  TImage::RegionType region = enhancedImage->GetLargestPossibleRegion();

  itk::ImageRegionConstIteratorWithIndex<TImage> enhancedIterator(enhancedImage, region);
  itk::ImageRegionConstIterator<TImage> maskIterator(candidateMask, region);

  for (enhancedIterator.GoToBegin(), maskIterator.GoToBegin();
       !enhancedIterator.IsAtEnd();
       ++enhancedIterator, ++maskIterator)
  {
    double maskValue = static_cast<double>(maskIterator.Get());
    double enhancedValue = static_cast<double>(enhancedIterator.Get());

    if (maskValue > 0.5 && enhancedValue >= seedThreshold)
    {
      SeedCandidate candidate;
      candidate.index = enhancedIterator.GetIndex();
      candidate.score = enhancedValue;
      candidates.push_back(candidate);
    }
  }

  std::sort(
    candidates.begin(),
    candidates.end(),
    [](const SeedCandidate& first, const SeedCandidate& second)
    {
      return first.score > second.score;
    }
  );

  double minimumDistanceSquared =
    parameters.regionGrowingMinimumSeedDistanceInVoxels *
    parameters.regionGrowingMinimumSeedDistanceInVoxels;

  for (const SeedCandidate& candidate : candidates)
  {
    bool isFarEnough = true;

    for (const TImage::IndexType& existingSeed : seeds)
    {
      double distanceSquared = 0.0;

      for (unsigned int dimension = 0; dimension < Dimension; dimension++)
      {
        double difference =
          static_cast<double>(candidate.index[dimension] - existingSeed[dimension]);

        distanceSquared += difference * difference;
      }

      if (distanceSquared < minimumDistanceSquared)
      {
        isFarEnough = false;
        break;
      }
    }

    if (isFarEnough)
    {
      seeds.push_back(candidate.index);
    }

    if (seeds.size() >= parameters.regionGrowingMaximumNumberOfSeeds)
    {
      break;
    }
  }

  std::cout << "Selected " << seeds.size()
            << " MRA seeds with percentile "
            << parameters.regionGrowingSeedPercentile
            << " and threshold "
            << seedThreshold
            << std::endl;

  return seeds;
}

// Create a binary image containing only the selected seeds
TImage::Pointer MRAProcessor::createSeedMask(
  TImage::Pointer referenceImage,
  const std::vector<TImage::IndexType>& seeds
) const
{
  TImage::Pointer seedMask = TImage::New();

  seedMask->SetRegions(referenceImage->GetLargestPossibleRegion());
  seedMask->SetSpacing(referenceImage->GetSpacing());
  seedMask->SetOrigin(referenceImage->GetOrigin());
  seedMask->SetDirection(referenceImage->GetDirection());
  seedMask->Allocate();
  seedMask->FillBuffer(0.0);

  for (const TImage::IndexType& seed : seeds)
  {
    if (seedMask->GetLargestPossibleRegion().IsInside(seed))
    {
      seedMask->SetPixel(seed, 1.0);
    }
  }

  return seedMask;
}

// Run connected region growing on the binary candidate mask
TImage::Pointer MRAProcessor::createRegionGrowingMaskFromSeeds(
  TImage::Pointer candidateMask,
  const std::vector<TImage::IndexType>& seeds
) const
{
  if (seeds.empty())
  {
    throw std::runtime_error("Cannot run MRA region growing: no seeds were selected.");
  }

  typedef itk::ConnectedThresholdImageFilter<TImage, TImage> TConnectedThresholdFilter;

  TConnectedThresholdFilter::Pointer connectedThresholdFilter =
    TConnectedThresholdFilter::New();

  connectedThresholdFilter->SetInput(candidateMask);

  // The region grows only inside the binary candidate mask.
  connectedThresholdFilter->SetLower(0.5);
  connectedThresholdFilter->SetUpper(1.0);
  connectedThresholdFilter->SetReplaceValue(1.0);

  connectedThresholdFilter->SetSeed(seeds[0]);

  for (std::size_t seedIndex = 1; seedIndex < seeds.size(); seedIndex++)
  {
    connectedThresholdFilter->AddSeed(seeds[seedIndex]);
  }

  try
  {
    connectedThresholdFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error running MRA seeded region growing." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = connectedThresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Build output file name for enhanced images
std::string MRAProcessor::buildEnhancedOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(
    imagePath.filename().string()
  );

  fs::path outputImageFileName =
    fs::path(outputImageFolder) / (baseName + "_enhanced.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for candidate vessel masks
std::string MRAProcessor::buildCandidateMaskOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(
    imagePath.filename().string()
  );

  fs::path outputImageFileName =
    fs::path(outputImageFolder) / (baseName + "_candidate_mask.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for seed masks
std::string MRAProcessor::buildSeedMaskOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(
    imagePath.filename().string()
  );

  fs::path outputImageFileName =
    fs::path(outputImageFolder) / (baseName + "_seeds.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for region growing masks
std::string MRAProcessor::buildRegionGrowingMaskOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(
    imagePath.filename().string()
  );

  fs::path outputImageFileName =
    fs::path(outputImageFolder) / (baseName + "_region_growing_mask.nii.gz");

  return outputImageFileName.string();
}

// Check if a string ends with a suffix
bool MRAProcessor::endsWithProcessing(
  const std::string& text,
  const std::string& suffix
) const
{
  if (suffix.size() > text.size())
  {
    return false;
  }

  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin());
}

// Remove NIfTI extension from a file name
std::string MRAProcessor::removeNiftiExtensionProcessing(
  const std::string& fileName
) const
{
  if (endsWithProcessing(fileName, ".nii.gz"))
  {
    return fileName.substr(0, fileName.size() - 7);
  }

  if (endsWithProcessing(fileName, ".nii"))
  {
    return fileName.substr(0, fileName.size() - 4);
  }

  return fs::path(fileName).stem().string();
}

// eof - MRAProcessing.cpp
