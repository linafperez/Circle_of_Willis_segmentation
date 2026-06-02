#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>

#include <itkImage.h>
#include <itkSymmetricSecondRankTensor.h>
#include <itkHessianToObjectnessMeasureImageFilter.h>
#include <itkMultiScaleHessianBasedMeasureImageFilter.h>
#include <itkRescaleIntensityImageFilter.h>
#include <itkMaximumImageFilter.h>
#include <itkFlatStructuringElement.h>
#include <itkWhiteTopHatImageFilter.h>
#include <itkMaximumImageFilter.h>
#include <itkBinaryThresholdImageFilter.h>
#include <itkOtsuThresholdImageFilter.h>
#include <itkBinaryBallStructuringElement.h>
#include <itkBinaryDilateImageFilter.h>
#include <itkInvertIntensityImageFilter.h>
#include <itkMultiplyImageFilter.h>
#include <itkAddImageFilter.h>
#include <itkShiftScaleImageFilter.h>
#include <cmath>
#include <stdexcept>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionConstIteratorWithIndex.h>
#include <itkConnectedThresholdImageFilter.h>

#include "CTAParameters.h"
#include "MRAParameters.h"

// Image type
const unsigned int Dimension = 3;
typedef float TPixel;
typedef itk::Image<TPixel, Dimension> TImage;

namespace fs = std::filesystem;

// Hessian image type
typedef itk::SymmetricSecondRankTensor<double, Dimension> THessianPixel;
typedef itk::Image<THessianPixel, Dimension> THessianImage;

// General operations functions
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

// Internal processing functions
bool endsWithProcessing(const std::string& text, const std::string& suffix);
std::string removeNiftiExtensionProcessing(const std::string& fileName);

std::string buildVesselnessOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder);
std::string buildEnhancedOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder);
std::string buildCandidateMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder);

TImage::Pointer computeCTATopHatEnhancement(TImage::Pointer inputImage, const CTAParameters& parameters);

TImage::Pointer createCTAIntensityCompatibilityMask(TImage::Pointer inputImage, const CTAParameters& parameters);
TImage::Pointer createMRAIntensityCompatibilityMask(TImage::Pointer inputImage, const MRAParameters& parameters);
TImage::Pointer createCTANonBoneMask(TImage::Pointer inputImage, const CTAParameters& parameters);

template <typename TParameters>
TImage::Pointer createOtsuHighTubularResponseMask(TImage::Pointer inputImage, const TParameters& parameters);

TImage::Pointer createCTAVesselCandidateMask(TImage::Pointer preprocessedImage, TImage::Pointer enhancedImage, const CTAParameters& parameters);
TImage::Pointer createMRAVesselCandidateMask(TImage::Pointer preprocessedImage, TImage::Pointer enhancedImage, const MRAParameters& parameters);

TImage::Pointer multiplyImages(TImage::Pointer firstImage, TImage::Pointer secondImage);
TImage::Pointer scaleImageByConstant(TImage::Pointer inputImage, double scaleValue);
TImage::Pointer combineMRAPreprocessedAndVesselness(TImage::Pointer preprocessedImage, TImage::Pointer vesselnessImage, const MRAParameters& parameters);

std::string buildSeedMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder);
std::string buildRegionGrowingMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder);
double computeMaskedPercentile(TImage::Pointer valueImage, TImage::Pointer maskImage, double percentile);

template <typename TParameters>
std::vector<TImage::IndexType> selectRegionGrowingSeeds(TImage::Pointer candidateMask, TImage::Pointer enhancedImage, const TParameters& parameters);

TImage::Pointer createSeedMask(TImage::Pointer referenceImage, const std::vector<TImage::IndexType>& seeds);
TImage::Pointer createRegionGrowingMaskFromSeeds(TImage::Pointer candidateMask, const std::vector<TImage::IndexType>& seeds);
void segmentCTAVesselsByRegionGrowingImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& candidateMaskFolder, const std::string& seedMaskFolder, const std::string& regionGrowingMaskFolder, const CTAParameters& parameters);
void segmentMRAVesselsByRegionGrowingImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& candidateMaskFolder, const std::string& seedMaskFolder, const std::string& regionGrowingMaskFolder, const MRAParameters& parameters);
TImage::Pointer createCTASeedNonBoneMask(TImage::Pointer inputImage, const CTAParameters& parameters);

// Rescale image intensities to [0, 1] after vesselness computation
template <typename TParameters>
TImage::Pointer rescaleEnhancedImage(TImage::Pointer inputImage, const TParameters& parameters)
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
    std::cerr << "Error rescaling vesselness image." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = rescaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Compute multiscale Hessian-based vesselness
template <typename TParameters>
TImage::Pointer computeHessianVesselness(TImage::Pointer inputImage, const TParameters& parameters)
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
    std::cerr << "Error computing Hessian-based vesselness." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer vesselnessImage = vesselnessFilter->GetOutput();
  vesselnessImage->DisconnectPipeline();

  TImage::Pointer rescaledVesselnessImage = rescaleEnhancedImage(
    vesselnessImage,
    parameters
  );

  return rescaledVesselnessImage;
}

// Compute multiscale white top-hat enhancement for CTA
TImage::Pointer computeCTATopHatEnhancement(
  TImage::Pointer inputImage,
  const CTAParameters& parameters
)
{
  typedef itk::FlatStructuringElement<Dimension> TStructuringElement;
  typedef itk::WhiteTopHatImageFilter<TImage, TImage, TStructuringElement> TTopHatFilter;
  typedef itk::MaximumImageFilter<TImage, TImage, TImage> TMaximumFilter;

  TImage::Pointer accumulatedTopHatImage = nullptr;

  for (unsigned int radiusValue = parameters.topHatRadiusMinimum;
       radiusValue <= parameters.topHatRadiusMaximum;
       radiusValue++)
  {
    TStructuringElement::RadiusType radius;
    radius.Fill(radiusValue);

    TStructuringElement structuringElement = TStructuringElement::Ball(radius);

    TTopHatFilter::Pointer topHatFilter = TTopHatFilter::New();

    topHatFilter->SetInput(inputImage);
    topHatFilter->SetKernel(structuringElement);

    try
    {
      topHatFilter->Update();
    }
    catch (itk::ExceptionObject& err)
    {
      std::cerr << "Error applying CTA top-hat enhancement." << std::endl;
      std::cerr << err << std::endl;
      throw;
    }

    TImage::Pointer currentTopHatImage = topHatFilter->GetOutput();
    currentTopHatImage->DisconnectPipeline();

    if (accumulatedTopHatImage.IsNull())
    {
      accumulatedTopHatImage = currentTopHatImage;
    }
    else
    {
      TMaximumFilter::Pointer maximumFilter = TMaximumFilter::New();

      maximumFilter->SetInput1(accumulatedTopHatImage);
      maximumFilter->SetInput2(currentTopHatImage);

      try
      {
        maximumFilter->Update();
      }
      catch (itk::ExceptionObject& err)
      {
        std::cerr << "Error combining CTA top-hat responses." << std::endl;
        std::cerr << err << std::endl;
        throw;
      }

      accumulatedTopHatImage = maximumFilter->GetOutput();
      accumulatedTopHatImage->DisconnectPipeline();
    }
  }

  return accumulatedTopHatImage;
}

// Create CTA intensity compatibility mask using normalized blood-compatible range
TImage::Pointer createCTAIntensityCompatibilityMask(
  TImage::Pointer inputImage,
  const CTAParameters& parameters
)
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
    std::cerr << "Error creating CTA intensity compatibility mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = thresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Create MRA intensity compatibility mask using normalized blood-compatible range
TImage::Pointer createMRAIntensityCompatibilityMask(
  TImage::Pointer inputImage,
  const MRAParameters& parameters
)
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

// Create CTA non-bone mask by thresholding and dilating high-intensity bone regions
TImage::Pointer createCTANonBoneMask(
  TImage::Pointer inputImage,
  const CTAParameters& parameters
)
{
  typedef itk::BinaryThresholdImageFilter<TImage, TImage> TBinaryThresholdFilter;
  typedef itk::BinaryBallStructuringElement<TPixel, Dimension> TStructuringElement;
  typedef itk::BinaryDilateImageFilter<TImage, TImage, TStructuringElement> TDilateFilter;
  typedef itk::InvertIntensityImageFilter<TImage, TImage> TInvertFilter;

  TBinaryThresholdFilter::Pointer boneThresholdFilter = TBinaryThresholdFilter::New();

  boneThresholdFilter->SetInput(inputImage);
  boneThresholdFilter->SetLowerThreshold(parameters.boneIntensityThreshold);
  boneThresholdFilter->SetUpperThreshold(parameters.normalizedMaximum);
  boneThresholdFilter->SetInsideValue(1.0);
  boneThresholdFilter->SetOutsideValue(0.0);

  TStructuringElement::SizeType radius;
  radius.Fill(parameters.boneMaskDilationRadius);

  TStructuringElement structuringElement;
  structuringElement.SetRadius(radius);
  structuringElement.CreateStructuringElement();

  TDilateFilter::Pointer dilateFilter = TDilateFilter::New();

  dilateFilter->SetInput(boneThresholdFilter->GetOutput());
  dilateFilter->SetKernel(structuringElement);
  dilateFilter->SetDilateValue(1.0);

  TInvertFilter::Pointer invertFilter = TInvertFilter::New();

  invertFilter->SetInput(dilateFilter->GetOutput());
  invertFilter->SetMaximum(1.0);

  try
  {
    invertFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error creating CTA non-bone mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = invertFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Create high tubular response mask using Otsu thresholding over the enhanced vessel map
template <typename TParameters>
TImage::Pointer createOtsuHighTubularResponseMask(
  TImage::Pointer inputImage,
  const TParameters& parameters
)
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
    std::cerr << "Error computing Otsu threshold for tubular response mask." << std::endl;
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
    std::cerr << "Error creating high tubular response mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = thresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Create final CTA vessel candidate mask using tubular response, blood-compatible intensity and non-bone constraint
TImage::Pointer createCTAVesselCandidateMask(
  TImage::Pointer preprocessedImage,
  TImage::Pointer enhancedImage,
  const CTAParameters& parameters
)
{
  TImage::Pointer tubularResponseMask = createOtsuHighTubularResponseMask(
    enhancedImage,
    parameters
  );

  TImage::Pointer intensityCompatibilityMask = createCTAIntensityCompatibilityMask(
    preprocessedImage,
    parameters
  );

  TImage::Pointer nonBoneMask = createCTANonBoneMask(
    preprocessedImage,
    parameters
  );

  TImage::Pointer bloodNonBoneMask = multiplyImages(
    intensityCompatibilityMask,
    nonBoneMask
  );

  TImage::Pointer candidateMask = multiplyImages(
    tubularResponseMask,
    bloodNonBoneMask
  );

  return candidateMask;
}

// Create final MRA vessel candidate mask using tubular response and blood-compatible intensity
TImage::Pointer createMRAVesselCandidateMask(
  TImage::Pointer preprocessedImage,
  TImage::Pointer enhancedImage,
  const MRAParameters& parameters
)
{
  TImage::Pointer tubularResponseMask = createOtsuHighTubularResponseMask(
    enhancedImage,
    parameters
  );

  TImage::Pointer intensityCompatibilityMask = createMRAIntensityCompatibilityMask(
    preprocessedImage,
    parameters
  );

  TImage::Pointer candidateMask = multiplyImages(
    tubularResponseMask,
    intensityCompatibilityMask
  );

  return candidateMask;
}

// Multiply two images voxel by voxel
TImage::Pointer multiplyImages(
  TImage::Pointer firstImage,
  TImage::Pointer secondImage
)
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
    std::cerr << "Error multiplying images." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = multiplyFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Combine masked CTA top-hat and masked vesselness responses
TImage::Pointer combineCTAEnhancedResponses(
  TImage::Pointer firstImage,
  TImage::Pointer secondImage,
  const CTAParameters& parameters
)
{
  typedef itk::MaximumImageFilter<TImage, TImage, TImage> TMaximumFilter;

  TMaximumFilter::Pointer maximumFilter = TMaximumFilter::New();

  maximumFilter->SetInput1(firstImage);
  maximumFilter->SetInput2(secondImage);

  try
  {
    maximumFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error combining CTA enhanced responses." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer combinedImage = maximumFilter->GetOutput();
  combinedImage->DisconnectPipeline();

  TImage::Pointer enhancedImage = rescaleEnhancedImage(
    combinedImage,
    parameters
  );

  return enhancedImage;
}

// Scale an image by a constant value
TImage::Pointer scaleImageByConstant(TImage::Pointer inputImage, double scaleValue)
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
    std::cerr << "Error scaling image by constant." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = shiftScaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Combine MRA preprocessed image with Hessian vesselness response
TImage::Pointer combineMRAPreprocessedAndVesselness(TImage::Pointer preprocessedImage, TImage::Pointer vesselnessImage, const MRAParameters& parameters)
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

  TImage::Pointer enhancedImage = rescaleEnhancedImage(
    combinedImage,
    parameters
  );

  return enhancedImage;
}

// Enhance all preprocessed CTA images using intensity-constrained top-hat, bone exclusion and Hessian vesselness
void enhanceCTAVesselsImageFolder(
  const std::string& inputImageFolder,
  const std::string& outputImageFolder,
  const CTAParameters& parameters
)
{
  fs::create_directories(outputImageFolder);

  std::vector<std::string> imageFiles = listImageFiles(inputImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Enhancing CTA vessels with constrained non-bone map: " << imageFileName << std::endl;

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer candidateMask = createCTAIntensityCompatibilityMask(
      inputImage,
      parameters
    );

    TImage::Pointer nonBoneMask = createCTANonBoneMask(
      inputImage,
      parameters
    );

    TImage::Pointer vascularCandidateMask = multiplyImages(
      candidateMask,
      nonBoneMask
    );

    TImage::Pointer topHatImage = computeCTATopHatEnhancement(
      inputImage,
      parameters
    );

    TImage::Pointer vesselnessImage = computeHessianVesselness(
      topHatImage,
      parameters
    );

    TImage::Pointer maskedTopHatImage = multiplyImages(
      topHatImage,
      vascularCandidateMask
    );

    TImage::Pointer maskedVesselnessImage = multiplyImages(
      vesselnessImage,
      vascularCandidateMask
    );

    TImage::Pointer enhancedImage = combineCTAEnhancedResponses(
      maskedTopHatImage,
      maskedVesselnessImage,
      parameters
    );

    std::string outputImageFileName = buildEnhancedOutputFileName(
      imageFileName,
      outputImageFolder
    );

    writeImage(enhancedImage, outputImageFileName);
  }
}

// Enhance all preprocessed MRA images using a hybrid intensity-vesselness map
void enhanceMRAVesselsImageFolder(const std::string& inputImageFolder, const std::string& outputImageFolder, const MRAParameters& parameters)
{
  fs::create_directories(outputImageFolder);

  std::vector<std::string> imageFiles = listImageFiles(inputImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Enhancing MRA vessels with hybrid map: " << imageFileName << std::endl;

    TImage::Pointer preprocessedImage = readImage(imageFileName);

    TImage::Pointer vesselnessImage = computeHessianVesselness(
      preprocessedImage,
      parameters
    );

    TImage::Pointer enhancedImage = combineMRAPreprocessedAndVesselness(
      preprocessedImage,
      vesselnessImage,
      parameters
    );

    std::string outputImageFileName = buildEnhancedOutputFileName(
      imageFileName,
      outputImageFolder
    );

    writeImage(enhancedImage, outputImageFileName);
  }
}

// Create CTA vessel candidate masks from preprocessed and enhanced images
void createCTAVesselCandidateMaskImageFolder(
  const std::string& preprocessedImageFolder,
  const std::string& enhancedImageFolder,
  const std::string& candidateMaskFolder,
  const CTAParameters& parameters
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

    std::cout << "Creating CTA vessel candidate mask from:" << std::endl;
    std::cout << "  Preprocessed image: " << imageFileName << std::endl;
    std::cout << "  Existing enhanced image: " << enhancedImageFileName << std::endl;

    TImage::Pointer enhancedImage = readImage(enhancedImageFileName);

    TImage::Pointer candidateMask = createCTAVesselCandidateMask(
      preprocessedImage,
      enhancedImage,
      parameters
    );

    std::string outputImageFileName = buildCandidateMaskOutputFileName(
      imageFileName,
      candidateMaskFolder
    );

    writeImage(candidateMask, outputImageFileName);
  }
}

// Create MRA vessel candidate masks from preprocessed and enhanced images
void createMRAVesselCandidateMaskImageFolder(
  const std::string& preprocessedImageFolder,
  const std::string& enhancedImageFolder,
  const std::string& candidateMaskFolder,
  const MRAParameters& parameters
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

    TImage::Pointer candidateMask = createMRAVesselCandidateMask(
      preprocessedImage,
      enhancedImage,
      parameters
    );

    std::string outputImageFileName = buildCandidateMaskOutputFileName(
      imageFileName,
      candidateMaskFolder
    );

    writeImage(candidateMask, outputImageFileName);
  }
}

// Build output file name for vesselness images
std::string buildVesselnessOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder)
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(
    imagePath.filename().string()
  );

  fs::path outputImageFileName =
    fs::path(outputImageFolder) / (baseName + "_vesselness.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for enhanced images
std::string buildEnhancedOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder)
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
std::string buildCandidateMaskOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
)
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

// Check if a string ends with a suffix
bool endsWithProcessing(const std::string& text, const std::string& suffix)
{
  if (suffix.size() > text.size())
  {
    return false;
  }

  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin());
}

// Remove NIfTI extension from a file name
std::string removeNiftiExtensionProcessing(const std::string& fileName)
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

double computeMaskedPercentile(
  TImage::Pointer valueImage,
  TImage::Pointer maskImage,
  double percentile
)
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
    throw std::runtime_error("Cannot compute percentile: candidate mask is empty.");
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

template <typename TParameters>
std::vector<TImage::IndexType> selectRegionGrowingSeeds(
  TImage::Pointer candidateMask,
  TImage::Pointer enhancedImage,
  const TParameters& parameters
)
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
            << " seeds with percentile "
            << parameters.regionGrowingSeedPercentile
            << " and threshold "
            << seedThreshold
            << std::endl;

  return seeds;
}

TImage::Pointer createCTASeedNonBoneMask(
  TImage::Pointer inputImage,
  const CTAParameters& parameters
)
{
  typedef itk::BinaryThresholdImageFilter<TImage, TImage> TBinaryThresholdFilter;
  typedef itk::BinaryBallStructuringElement<TPixel, Dimension> TStructuringElement;
  typedef itk::BinaryDilateImageFilter<TImage, TImage, TStructuringElement> TDilateFilter;
  typedef itk::InvertIntensityImageFilter<TImage, TImage> TInvertFilter;

  TBinaryThresholdFilter::Pointer boneThresholdFilter = TBinaryThresholdFilter::New();

  boneThresholdFilter->SetInput(inputImage);
  boneThresholdFilter->SetLowerThreshold(parameters.seedBoneIntensityThreshold);
  boneThresholdFilter->SetUpperThreshold(parameters.normalizedMaximum);
  boneThresholdFilter->SetInsideValue(1.0);
  boneThresholdFilter->SetOutsideValue(0.0);

  TStructuringElement::SizeType radius;
  radius.Fill(parameters.seedBoneMaskDilationRadius);

  TStructuringElement structuringElement;
  structuringElement.SetRadius(radius);
  structuringElement.CreateStructuringElement();

  TDilateFilter::Pointer dilateFilter = TDilateFilter::New();

  dilateFilter->SetInput(boneThresholdFilter->GetOutput());
  dilateFilter->SetKernel(structuringElement);
  dilateFilter->SetDilateValue(1.0);

  TInvertFilter::Pointer invertFilter = TInvertFilter::New();

  invertFilter->SetInput(dilateFilter->GetOutput());
  invertFilter->SetMaximum(1.0);

  try
  {
    invertFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error creating strict CTA seed non-bone mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = invertFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

TImage::Pointer createSeedMask(
  TImage::Pointer referenceImage,
  const std::vector<TImage::IndexType>& seeds
)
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

TImage::Pointer createRegionGrowingMaskFromSeeds(
  TImage::Pointer candidateMask,
  const std::vector<TImage::IndexType>& seeds
)
{
  if (seeds.empty())
  {
    throw std::runtime_error("Cannot run region growing: no seeds were selected.");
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
    std::cerr << "Error running seeded region growing." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = connectedThresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

void segmentCTAVesselsByRegionGrowingImageFolder(
  const std::string& preprocessedImageFolder,
  const std::string& enhancedImageFolder,
  const std::string& candidateMaskFolder,
  const std::string& seedMaskFolder,
  const std::string& regionGrowingMaskFolder,
  const CTAParameters& parameters
)
{
  fs::create_directories(seedMaskFolder);
  fs::create_directories(regionGrowingMaskFolder);

  std::vector<std::string> imageFiles = listImageFiles(preprocessedImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Running CTA seeded region growing for: "
              << imageFileName << std::endl;

    TImage::Pointer preprocessedImage = readImage(imageFileName);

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

    // Use the candidate mask as the growth domain to avoid losing weak vessel fragments.
    TImage::Pointer growthMask = candidateMask;

    // Use a stricter non-bone mask only for seed selection to avoid placing seeds on bone.
    TImage::Pointer seedNonBoneMask = createCTASeedNonBoneMask(
      preprocessedImage,
      parameters
    );

    TImage::Pointer seedSelectionMask = multiplyImages(
      candidateMask,
      seedNonBoneMask
    );

    std::vector<TImage::IndexType> seeds = selectRegionGrowingSeeds(
      seedSelectionMask,
      enhancedImage,
      parameters
    );

    TImage::Pointer seedMask = createSeedMask(
      growthMask,
      seeds
    );

    TImage::Pointer regionGrowingMask = createRegionGrowingMaskFromSeeds(
      growthMask,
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

void segmentMRAVesselsByRegionGrowingImageFolder(
  const std::string& preprocessedImageFolder,
  const std::string& enhancedImageFolder,
  const std::string& candidateMaskFolder,
  const std::string& seedMaskFolder,
  const std::string& regionGrowingMaskFolder,
  const MRAParameters& parameters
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
      enhancedImage,
      parameters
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

std::string buildSeedMaskOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
)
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

std::string buildRegionGrowingMaskOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
)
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

// eof - processing.cpp
