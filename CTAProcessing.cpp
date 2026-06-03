#include "CTAProcessor.h"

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
#include <itkMaximumImageFilter.h>
#include <itkFlatStructuringElement.h>
#include <itkWhiteTopHatImageFilter.h>
#include <itkBinaryThresholdImageFilter.h>
#include <itkOtsuThresholdImageFilter.h>
#include <itkBinaryBallStructuringElement.h>
#include <itkBinaryDilateImageFilter.h>
#include <itkInvertIntensityImageFilter.h>
#include <itkMultiplyImageFilter.h>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionConstIteratorWithIndex.h>
#include <itkConnectedThresholdImageFilter.h>
#include <itkConnectedComponentImageFilter.h>
#include <itkRelabelComponentImageFilter.h>
#include <itkImageRegionIterator.h>

// General operations functions implemented in general_operations.cpp
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

namespace fs = std::filesystem;
typedef itk::Image<unsigned int, Dimension> TLabelImage;

// Enhance all preprocessed CTA images using intensity-constrained top-hat, bone exclusion and Hessian vesselness
void CTAProcessor::enhanceVesselsImageFolder(const std::string& inputImageFolder, const std::string& outputImageFolder)
{
  fs::create_directories(outputImageFolder);

  std::vector<std::string> imageFiles = listImageFiles(inputImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Enhancing CTA vessels with constrained non-bone map: " << imageFileName << std::endl;

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer candidateMask = createIntensityCompatibilityMask(inputImage);

    TImage::Pointer nonBoneMask = createNonBoneMask(inputImage);

    TImage::Pointer vascularCandidateMask = multiplyImages(candidateMask,nonBoneMask);

    TImage::Pointer topHatImage = computeTopHatEnhancement(inputImage);

    TImage::Pointer vesselnessImage = computeHessianVesselness(topHatImage);

    TImage::Pointer maskedTopHatImage = multiplyImages(topHatImage,vascularCandidateMask);

    TImage::Pointer maskedVesselnessImage = multiplyImages(vesselnessImage, vascularCandidateMask);

    TImage::Pointer enhancedImage = combineEnhancedResponses(maskedTopHatImage, maskedVesselnessImage);

    std::string outputImageFileName = buildEnhancedOutputFileName(imageFileName, outputImageFolder);

    writeImage(enhancedImage, outputImageFileName);
  }
}

// Create CTA vessel candidate masks from preprocessed and enhanced images
void CTAProcessor::createVesselCandidateMaskImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& candidateMaskFolder)
{
  fs::create_directories(candidateMaskFolder);

  std::vector<std::string> imageFiles = listImageFiles(preprocessedImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    TImage::Pointer preprocessedImage = readImage(imageFileName);

    std::string enhancedImageFileName = buildEnhancedOutputFileName(imageFileName, enhancedImageFolder);

    std::cout << "Creating CTA vessel candidate mask from:" << std::endl;
    std::cout << "  Preprocessed image: " << imageFileName << std::endl;
    std::cout << "  Existing enhanced image: " << enhancedImageFileName << std::endl;

    TImage::Pointer enhancedImage = readImage(enhancedImageFileName);

    TImage::Pointer candidateMask = createVesselCandidateMask(preprocessedImage, enhancedImage);

    std::string outputImageFileName = buildCandidateMaskOutputFileName(imageFileName, candidateMaskFolder);

    writeImage(candidateMask, outputImageFileName);
  }
}

// Segment CTA vessels by seeded region growing
void CTAProcessor::segmentVesselsByRegionGrowingImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& candidateMaskFolder, const std::string& seedMaskFolder, const std::string& regionGrowingMaskFolder)
{
  fs::create_directories(seedMaskFolder);
  fs::create_directories(regionGrowingMaskFolder);

  std::vector<std::string> imageFiles = listImageFiles(preprocessedImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Running CTA seeded region growing for: " << imageFileName << std::endl;

    TImage::Pointer preprocessedImage = readImage(imageFileName);

    std::string enhancedImageFileName = buildEnhancedOutputFileName(imageFileName, enhancedImageFolder);

    std::string candidateMaskFileName = buildCandidateMaskOutputFileName(imageFileName, candidateMaskFolder);

    TImage::Pointer enhancedImage = readImage(enhancedImageFileName);
    TImage::Pointer candidateMask = readImage(candidateMaskFileName);

    // Create a central anatomical support mask to restrict the segmentation to the Circle of Willis region.
    TImage::Pointer anatomicalSupportMask = createCoWAnatomicalSupportMask(preprocessedImage);

    // Use the candidate mask as the growth domain to preserve thin vessel branches.
    // Bone exclusion was already applied when creating the candidate mask.
    TImage::Pointer growthMask = candidateMask;

    // Restrict the region growing domain to the central Circle of Willis anatomical support.
    growthMask = multiplyImages(growthMask, anatomicalSupportMask);

    // Strict non-bone mask only for seed selection.
    // This avoids placing seeds directly on bone or very bright calcified regions.
    TImage::Pointer seedNonBoneMask = createSeedNonBoneMask(preprocessedImage);
    TImage::Pointer seedSelectionMask = multiplyImages(candidateMask, seedNonBoneMask);

    // Restrict seed selection to the central Circle of Willis anatomical support.
    seedSelectionMask = multiplyImages(seedSelectionMask, anatomicalSupportMask);

    std::vector<TImage::IndexType> seeds = selectRegionGrowingSeeds(seedSelectionMask, enhancedImage);

    TImage::Pointer seedMask = createSeedMask(growthMask, seeds);

    TImage::Pointer regionGrowingMask = createRegionGrowingMaskFromSeeds(growthMask, seeds);

    std::string seedOutputFileName = buildSeedMaskOutputFileName(imageFileName, seedMaskFolder);

    std::string regionGrowingOutputFileName = buildRegionGrowingMaskOutputFileName(imageFileName, regionGrowingMaskFolder);

    writeImage(seedMask, seedOutputFileName);
    writeImage(regionGrowingMask, regionGrowingOutputFileName);
  }
}

// Rescale image intensities to [0, 1] after vesselness computation
TImage::Pointer CTAProcessor::rescaleEnhancedImage(TImage::Pointer inputImage) const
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
    std::cerr << "Error rescaling CTA vesselness image." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = rescaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Compute multiscale Hessian-based vesselness
TImage::Pointer CTAProcessor::computeHessianVesselness(TImage::Pointer inputImage) const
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
    std::cerr << "Error computing CTA Hessian-based vesselness." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer vesselnessImage = vesselnessFilter->GetOutput();
  vesselnessImage->DisconnectPipeline();

  return rescaleEnhancedImage(vesselnessImage);
}

// Compute multiscale white top-hat enhancement for CTA
TImage::Pointer CTAProcessor::computeTopHatEnhancement(TImage::Pointer inputImage) const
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
TImage::Pointer CTAProcessor::createIntensityCompatibilityMask(TImage::Pointer inputImage) const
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

// Create CTA non-bone mask by thresholding and dilating high-intensity bone regions
TImage::Pointer CTAProcessor::createNonBoneMask(TImage::Pointer inputImage) const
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

// Create strict CTA non-bone mask only for seed selection
TImage::Pointer CTAProcessor::createSeedNonBoneMask(TImage::Pointer inputImage) const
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

// Create a central anatomical support mask for the Circle of Willis region
TImage::Pointer CTAProcessor::createCoWAnatomicalSupportMask(TImage::Pointer referenceImage) const
{
  TImage::Pointer supportMask = TImage::New();

  TImage::RegionType region = referenceImage->GetLargestPossibleRegion();
  TImage::SizeType size = region.GetSize();
  TImage::IndexType start = region.GetIndex();

  supportMask->SetRegions(region);
  supportMask->SetSpacing(referenceImage->GetSpacing());
  supportMask->SetOrigin(referenceImage->GetOrigin());
  supportMask->SetDirection(referenceImage->GetDirection());
  supportMask->Allocate();
  supportMask->FillBuffer(0.0);

  if (!parameters.useCoWAnatomicalSupportMask)
  {
    supportMask->FillBuffer(1.0);
    return supportMask;
  }

  double centerX = static_cast<double>(start[0]) + parameters.cowSupportCenterXFraction * static_cast<double>(size[0] - 1);
  double centerY = static_cast<double>(start[1]) + parameters.cowSupportCenterYFraction * static_cast<double>(size[1] - 1);
  double centerZ = static_cast<double>(start[2]) + parameters.cowSupportCenterZFraction * static_cast<double>(size[2] - 1);

  double radiusX = parameters.cowSupportRadiusXFraction * static_cast<double>(size[0]);
  double radiusY = parameters.cowSupportRadiusYFraction * static_cast<double>(size[1]);
  double radiusZ = parameters.cowSupportRadiusZFraction * static_cast<double>(size[2]);

  radiusX = std::max(radiusX, 1.0);
  radiusY = std::max(radiusY, 1.0);
  radiusZ = std::max(radiusZ, 1.0);

  itk::ImageRegionIterator<TImage> supportIterator(supportMask, region);

  for (supportIterator.GoToBegin(); !supportIterator.IsAtEnd(); ++supportIterator)
  {
    TImage::IndexType index = supportIterator.GetIndex();

    double normalizedX = (static_cast<double>(index[0]) - centerX) / radiusX;
    double normalizedY = (static_cast<double>(index[1]) - centerY) / radiusY;
    double normalizedZ = (static_cast<double>(index[2]) - centerZ) / radiusZ;

    double ellipsoidValue =
      normalizedX * normalizedX +
      normalizedY * normalizedY +
      normalizedZ * normalizedZ;

    if (ellipsoidValue <= 1.0)
    {
      supportIterator.Set(1.0);
    }
    else
    {
      supportIterator.Set(0.0);
    }
  }

  return supportMask;
}

// Create high tubular response mask using Otsu thresholding over the enhanced vessel map
TImage::Pointer CTAProcessor::createOtsuHighTubularResponseMask(TImage::Pointer inputImage) const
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
    std::cerr << "Error computing Otsu threshold for CTA tubular response mask." << std::endl;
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
    std::cerr << "Error creating CTA high tubular response mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = thresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Create high tubular response mask using a percentile computed only inside a support mask
TImage::Pointer CTAProcessor::createMaskedHighTubularResponseMask(TImage::Pointer enhancedImage, TImage::Pointer supportMask) const
{
  double maskedThreshold = computeMaskedPercentile(enhancedImage, supportMask, parameters.tubularResponseMaskedPercentile);

  TImage::Pointer outputMask = TImage::New();

  outputMask->SetRegions(enhancedImage->GetLargestPossibleRegion());
  outputMask->SetSpacing(enhancedImage->GetSpacing());
  outputMask->SetOrigin(enhancedImage->GetOrigin());
  outputMask->SetDirection(enhancedImage->GetDirection());
  outputMask->Allocate();
  outputMask->FillBuffer(0.0);

  itk::ImageRegionConstIterator<TImage> enhancedIterator(enhancedImage, enhancedImage->GetLargestPossibleRegion());

  itk::ImageRegionConstIterator<TImage> supportIterator(supportMask, supportMask->GetLargestPossibleRegion());

  itk::ImageRegionIterator<TImage> outputIterator(outputMask, outputMask->GetLargestPossibleRegion());

  for (enhancedIterator.GoToBegin(), supportIterator.GoToBegin(), outputIterator.GoToBegin(); !enhancedIterator.IsAtEnd(); ++enhancedIterator, ++supportIterator, ++outputIterator)
  {
    double enhancedValue = static_cast<double>(enhancedIterator.Get());
    double supportValue = static_cast<double>(supportIterator.Get());

    if (supportValue > 0.5 && enhancedValue >= maskedThreshold)
    {
      outputIterator.Set(1.0);
    }
    else
    {
      outputIterator.Set(0.0);
    }
  }

  std::cout << "CTA masked tubular threshold: " << maskedThreshold << " using percentile " << parameters.tubularResponseMaskedPercentile << std::endl;

  return outputMask;
}

// Multiply two images voxel by voxel
TImage::Pointer CTAProcessor::multiplyImages(TImage::Pointer firstImage, TImage::Pointer secondImage) const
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
    std::cerr << "Error multiplying CTA images." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = multiplyFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Combine masked CTA top-hat and masked vesselness responses
TImage::Pointer CTAProcessor::combineEnhancedResponses(TImage::Pointer firstImage, TImage::Pointer secondImage) const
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

  return rescaleEnhancedImage(combinedImage);
}

TImage::Pointer CTAProcessor::createVesselCandidateMask(TImage::Pointer preprocessedImage, TImage::Pointer enhancedImage) const
{
  TImage::Pointer intensityCompatibilityMask = createIntensityCompatibilityMask(preprocessedImage);

  TImage::Pointer nonBoneMask = createNonBoneMask(preprocessedImage);

  TImage::Pointer bloodNonBoneMask = multiplyImages(intensityCompatibilityMask, nonBoneMask);

  TImage::Pointer rawCandidateMask = createMaskedHighTubularResponseMask(enhancedImage, bloodNonBoneMask);

  TImage::Pointer refinedCandidateMask = refineCandidateMask(rawCandidateMask);

  return refinedCandidateMask;
}

// Check whether a voxel index is located on the image border
bool CTAProcessor::isOnImageBorder(const TImage::IndexType& index, const TImage::RegionType& region) const
{
  TImage::IndexType start = region.GetIndex();
  TImage::SizeType size = region.GetSize();

  for (unsigned int dimension = 0; dimension < Dimension; dimension++)
  {
    long lowerBorder = static_cast<long>(start[dimension]);
    long upperBorder =
      static_cast<long>(start[dimension]) +
      static_cast<long>(size[dimension]) - 1;

    long currentIndex = static_cast<long>(index[dimension]);

    if (currentIndex == lowerBorder || currentIndex == upperBorder)
    {
      return true;
    }
  }

  return false;
}

// Refine CTA candidate mask by removing small, very large and border-touching components
TImage::Pointer CTAProcessor::refineCandidateMask(
  TImage::Pointer candidateMask
) const
{
  typedef itk::ConnectedComponentImageFilter<TImage, TLabelImage> TConnectedComponentFilter;
  typedef itk::RelabelComponentImageFilter<TLabelImage, TLabelImage> TRelabelComponentFilter;

  TConnectedComponentFilter::Pointer connectedComponentFilter =
    TConnectedComponentFilter::New();

  connectedComponentFilter->SetInput(candidateMask);

  TRelabelComponentFilter::Pointer relabelComponentFilter =
    TRelabelComponentFilter::New();

  relabelComponentFilter->SetInput(connectedComponentFilter->GetOutput());

  try
  {
    relabelComponentFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error refining CTA candidate mask with connected components." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TLabelImage::Pointer labelImage = relabelComponentFilter->GetOutput();
  labelImage->DisconnectPipeline();

  unsigned int numberOfObjects = relabelComponentFilter->GetNumberOfObjects();

  std::vector<bool> keepComponent(numberOfObjects + 1, false);

  for (unsigned int label = 1; label <= numberOfObjects; label++)
  {
    unsigned long componentSize =
      relabelComponentFilter->GetSizeOfObjectsInPixels()[label - 1];

    bool keepBySize =
      componentSize >= parameters.candidateMinimumComponentSize &&
      componentSize <= parameters.candidateMaximumComponentSize;

    keepComponent[label] = keepBySize;
  }

  if (parameters.removeCandidateBorderComponents)
  {
    TImage::RegionType region = candidateMask->GetLargestPossibleRegion();

    itk::ImageRegionConstIteratorWithIndex<TLabelImage> labelIterator(labelImage, labelImage->GetLargestPossibleRegion());

    for (labelIterator.GoToBegin(); !labelIterator.IsAtEnd(); ++labelIterator)
    {
      unsigned int label = labelIterator.Get();

      if (label == 0 || label > numberOfObjects)
      {
        continue;
      }

      if (isOnImageBorder(labelIterator.GetIndex(), region))
      {
        keepComponent[label] = false;
      }
    }
  }

  TImage::Pointer refinedMask = TImage::New();

  refinedMask->SetRegions(candidateMask->GetLargestPossibleRegion());
  refinedMask->SetSpacing(candidateMask->GetSpacing());
  refinedMask->SetOrigin(candidateMask->GetOrigin());
  refinedMask->SetDirection(candidateMask->GetDirection());
  refinedMask->Allocate();
  refinedMask->FillBuffer(0.0);

  itk::ImageRegionConstIterator<TLabelImage> labelIterator(labelImage, labelImage->GetLargestPossibleRegion());

  itk::ImageRegionIterator<TImage> outputIterator(refinedMask, refinedMask->GetLargestPossibleRegion());

  for (labelIterator.GoToBegin(), outputIterator.GoToBegin(); !labelIterator.IsAtEnd(); ++labelIterator, ++outputIterator)
  {
    unsigned int label = labelIterator.Get();

    if (label > 0 && label <= numberOfObjects && keepComponent[label])
    {
      outputIterator.Set(1.0);
    }
    else
    {
      outputIterator.Set(0.0);
    }
  }

  std::cout << "CTA candidate mask refinement: " << numberOfObjects << " connected components analyzed." << std::endl;

  return refinedMask;
}

// Compute percentile of enhanced values only inside the mask
double CTAProcessor::computeMaskedPercentile(TImage::Pointer valueImage, TImage::Pointer maskImage, double percentile) const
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
    throw std::runtime_error("Cannot compute percentile: CTA candidate mask is empty.");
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

// Select high-confidence seeds inside a CTA seed-selection mask
std::vector<TImage::IndexType> CTAProcessor::selectRegionGrowingSeeds(TImage::Pointer candidateMask, TImage::Pointer enhancedImage) const
{
  struct SeedCandidate
  {
    TImage::IndexType index;
    double score;
  };

  std::vector<SeedCandidate> candidates;
  std::vector<TImage::IndexType> seeds;

  double seedThreshold = computeMaskedPercentile(enhancedImage, candidateMask, parameters.regionGrowingSeedPercentile);

  TImage::RegionType region = enhancedImage->GetLargestPossibleRegion();

  itk::ImageRegionConstIteratorWithIndex<TImage> enhancedIterator(enhancedImage, region);
  itk::ImageRegionConstIterator<TImage> maskIterator(candidateMask, region);

  for (enhancedIterator.GoToBegin(), maskIterator.GoToBegin(); !enhancedIterator.IsAtEnd(); ++enhancedIterator, ++maskIterator)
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

  std::sort(candidates.begin(), candidates.end(), [](const SeedCandidate& first, const SeedCandidate& second)
    {
      return first.score > second.score;
    }
  );

  double minimumDistanceSquared = parameters.regionGrowingMinimumSeedDistanceInVoxels * parameters.regionGrowingMinimumSeedDistanceInVoxels;

  for (const SeedCandidate& candidate : candidates)
  {
    bool isFarEnough = true;

    for (const TImage::IndexType& existingSeed : seeds)
    {
      double distanceSquared = 0.0;

      for (unsigned int dimension = 0; dimension < Dimension; dimension++)
      {
        double difference = static_cast<double>(candidate.index[dimension] - existingSeed[dimension]);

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

  std::cout << "Selected " << seeds.size() << " CTA seeds with percentile " << parameters.regionGrowingSeedPercentile << " and threshold " << seedThreshold << std::endl;

  return seeds;
}

// Create a binary image containing only the selected seeds
TImage::Pointer CTAProcessor::createSeedMask(TImage::Pointer referenceImage, const std::vector<TImage::IndexType>& seeds) const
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
TImage::Pointer CTAProcessor::createRegionGrowingMaskFromSeeds(TImage::Pointer candidateMask, const std::vector<TImage::IndexType>& seeds) const
{
  if (seeds.empty())
  {
    throw std::runtime_error("Cannot run CTA region growing: no seeds were selected.");
  }

  typedef itk::ConnectedThresholdImageFilter<TImage, TImage> TConnectedThresholdFilter;

  TConnectedThresholdFilter::Pointer connectedThresholdFilter = TConnectedThresholdFilter::New();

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
    std::cerr << "Error running CTA seeded region growing." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = connectedThresholdFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Build output file name for enhanced images
std::string CTAProcessor::buildEnhancedOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_enhanced.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for candidate vessel masks
std::string CTAProcessor::buildCandidateMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_candidate_mask.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for seed masks
std::string CTAProcessor::buildSeedMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_seeds.nii.gz");

  return outputImageFileName.string();
}

// Build output file name for region growing masks
std::string CTAProcessor::buildRegionGrowingMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_region_growing_mask.nii.gz");

  return outputImageFileName.string();
}

// Check if a string ends with a suffix
bool CTAProcessor::endsWithProcessing(const std::string& text, const std::string& suffix) const
{
  if (suffix.size() > text.size())
  {
    return false;
  }

  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin());
}

// Remove NIfTI extension from a file name
std::string CTAProcessor::removeNiftiExtensionProcessing(const std::string& fileName) const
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

// eof - CTAProcessing.cpp
