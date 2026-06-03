#include "CTAProcessor.h"

#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>

#include <itkMultiplyImageFilter.h>
#include <itkBinaryBallStructuringElement.h>
#include <itkBinaryMorphologicalClosingImageFilter.h>
#include <itkBinaryMorphologicalOpeningImageFilter.h>
#include <itkVotingBinaryIterativeHoleFillingImageFilter.h>
#include <itkBinaryMedianImageFilter.h>
#include <itkConnectedComponentImageFilter.h>
#include <itkRelabelComponentImageFilter.h>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIterator.h>

// General operations functions implemented in general_operations.cpp
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

namespace fs = std::filesystem;
typedef itk::Image<unsigned int, Dimension> TPostLabelImage;

// Remove bone-compatible regions from the final CTA mask
TImage::Pointer CTAProcessor::removeBoneFromFinalMask(TImage::Pointer preprocessedImage, TImage::Pointer inputMask) const
{
  if (!parameters.postprocessingBoneRemovalEnabled)
  {
    return inputMask;
  }

  TImage::Pointer nonBoneMask = createNonBoneMask(preprocessedImage);

  TImage::Pointer outputMask = multiplyImages(inputMask, nonBoneMask);

  return outputMask;
}

// Remove very small isolated components from the final CTA mask
TImage::Pointer CTAProcessor::removeSmallFinalComponents(TImage::Pointer inputMask) const
{
  typedef itk::ConnectedComponentImageFilter<TImage, TPostLabelImage> TConnectedComponentFilter;
  typedef itk::RelabelComponentImageFilter<TPostLabelImage, TPostLabelImage> TRelabelComponentFilter;

  TConnectedComponentFilter::Pointer connectedComponentFilter = TConnectedComponentFilter::New();

  connectedComponentFilter->SetInput(inputMask);

  TRelabelComponentFilter::Pointer relabelComponentFilter = TRelabelComponentFilter::New();

  relabelComponentFilter->SetInput(connectedComponentFilter->GetOutput());

  try
  {
    relabelComponentFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error removing small CTA final components." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TPostLabelImage::Pointer labelImage = relabelComponentFilter->GetOutput();
  labelImage->DisconnectPipeline();

  unsigned int numberOfObjects = relabelComponentFilter->GetNumberOfObjects();

  std::vector<bool> keepComponent(numberOfObjects + 1, false);

  for (unsigned int label = 1; label <= numberOfObjects; label++)
  {
    unsigned long componentSize = relabelComponentFilter->GetSizeOfObjectsInPixels()[label - 1];

    keepComponent[label] = componentSize >= parameters.postprocessingMinimumComponentSize;
  }

  TImage::Pointer outputMask = TImage::New();

  outputMask->SetRegions(inputMask->GetLargestPossibleRegion());
  outputMask->SetSpacing(inputMask->GetSpacing());
  outputMask->SetOrigin(inputMask->GetOrigin());
  outputMask->SetDirection(inputMask->GetDirection());
  outputMask->Allocate();
  outputMask->FillBuffer(0.0);

  itk::ImageRegionConstIterator<TPostLabelImage> labelIterator(labelImage, labelImage->GetLargestPossibleRegion());

  itk::ImageRegionIterator<TImage> outputIterator(outputMask, outputMask->GetLargestPossibleRegion());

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

  return outputMask;
}

// Keep only the main connected components of the final CTA vessel mask
TImage::Pointer CTAProcessor::keepMainFinalComponents(TImage::Pointer inputMask) const
{
  typedef itk::ConnectedComponentImageFilter<TImage, TPostLabelImage> TConnectedComponentFilter;
  typedef itk::RelabelComponentImageFilter<TPostLabelImage, TPostLabelImage> TRelabelComponentFilter;

  const unsigned int maximumNumberOfMainComponents = 6;
  const double minimumRelativeComponentSize = 0.03;

  TConnectedComponentFilter::Pointer connectedComponentFilter = TConnectedComponentFilter::New();
  connectedComponentFilter->SetInput(inputMask);

  TRelabelComponentFilter::Pointer relabelComponentFilter = TRelabelComponentFilter::New();
  relabelComponentFilter->SetInput(connectedComponentFilter->GetOutput());

  try
  {
    relabelComponentFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error keeping main CTA final components." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TPostLabelImage::Pointer labelImage = relabelComponentFilter->GetOutput();
  labelImage->DisconnectPipeline();

  unsigned int numberOfObjects = relabelComponentFilter->GetNumberOfObjects();

  TImage::Pointer outputMask = TImage::New();

  outputMask->SetRegions(inputMask->GetLargestPossibleRegion());
  outputMask->SetSpacing(inputMask->GetSpacing());
  outputMask->SetOrigin(inputMask->GetOrigin());
  outputMask->SetDirection(inputMask->GetDirection());
  outputMask->Allocate();
  outputMask->FillBuffer(0.0);

  if (numberOfObjects == 0)
  {
    return outputMask;
  }

  unsigned long largestComponentSize =
    relabelComponentFilter->GetSizeOfObjectsInPixels()[0];

  std::vector<bool> keepComponent(numberOfObjects + 1, false);

  for (unsigned int label = 1; label <= numberOfObjects; label++)
  {
    unsigned long componentSize =
      relabelComponentFilter->GetSizeOfObjectsInPixels()[label - 1];

    bool keepByAbsoluteSize =
      componentSize >= parameters.postprocessingMinimumComponentSize;

    bool keepByMainRank =
      label <= maximumNumberOfMainComponents;

    bool keepByRelativeSize =
      static_cast<double>(componentSize) >=
      minimumRelativeComponentSize * static_cast<double>(largestComponentSize);

    keepComponent[label] =
      keepByAbsoluteSize &&
      (keepByMainRank || keepByRelativeSize);
  }

  itk::ImageRegionConstIterator<TPostLabelImage> labelIterator(
    labelImage,
    labelImage->GetLargestPossibleRegion()
  );

  itk::ImageRegionIterator<TImage> outputIterator(
    outputMask,
    outputMask->GetLargestPossibleRegion()
  );

  for (labelIterator.GoToBegin(), outputIterator.GoToBegin();
       !labelIterator.IsAtEnd();
       ++labelIterator, ++outputIterator)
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

  std::cout << "CTA final main component filtering: "
            << numberOfObjects
            << " components analyzed. Largest size: "
            << largestComponentSize
            << std::endl;

  return outputMask;
}

// Apply soft binary closing to reconnect tiny gaps
TImage::Pointer CTAProcessor::applySoftClosing(TImage::Pointer inputMask) const
{
  if (parameters.postprocessingClosingRadius == 0)
  {
    return inputMask;
  }

  typedef itk::BinaryBallStructuringElement<TPixel, Dimension> TStructuringElement;
  typedef itk::BinaryMorphologicalClosingImageFilter<TImage, TImage, TStructuringElement> TClosingFilter;

  TStructuringElement::SizeType radius;
  radius.Fill(parameters.postprocessingClosingRadius);

  TStructuringElement structuringElement;
  structuringElement.SetRadius(radius);
  structuringElement.CreateStructuringElement();

  TClosingFilter::Pointer closingFilter = TClosingFilter::New();

  closingFilter->SetInput(inputMask);
  closingFilter->SetKernel(structuringElement);
  closingFilter->SetForegroundValue(1.0);

  try
  {
    closingFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error applying CTA final closing." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputMask = closingFilter->GetOutput();
  outputMask->DisconnectPipeline();

  return outputMask;
}

// Apply soft binary opening to remove tiny spurious structures
TImage::Pointer CTAProcessor::applySoftOpening(TImage::Pointer inputMask) const
{
  if (parameters.postprocessingOpeningRadius == 0)
  {
    return inputMask;
  }

  typedef itk::BinaryBallStructuringElement<TPixel, Dimension> TStructuringElement;
  typedef itk::BinaryMorphologicalOpeningImageFilter<TImage, TImage, TStructuringElement> TOpeningFilter;

  TStructuringElement::SizeType radius;
  radius.Fill(parameters.postprocessingOpeningRadius);

  TStructuringElement structuringElement;
  structuringElement.SetRadius(radius);
  structuringElement.CreateStructuringElement();

  TOpeningFilter::Pointer openingFilter = TOpeningFilter::New();

  openingFilter->SetInput(inputMask);
  openingFilter->SetKernel(structuringElement);
  openingFilter->SetForegroundValue(1.0);

  try
  {
    openingFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error applying CTA final opening." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputMask = openingFilter->GetOutput();
  outputMask->DisconnectPipeline();

  return outputMask;
}

// Fill small internal holes in the final CTA vessel mask
TImage::Pointer CTAProcessor::fillInternalHoles(TImage::Pointer inputMask) const
{
  if (parameters.postprocessingHoleFillingRadius == 0)
  {
    return inputMask;
  }

  typedef itk::VotingBinaryIterativeHoleFillingImageFilter<TImage> THoleFillingFilter;

  THoleFillingFilter::Pointer holeFillingFilter = THoleFillingFilter::New();

  TImage::SizeType radius;
  radius.Fill(parameters.postprocessingHoleFillingRadius);

  holeFillingFilter->SetInput(inputMask);
  holeFillingFilter->SetRadius(radius);
  holeFillingFilter->SetBackgroundValue(0.0);
  holeFillingFilter->SetForegroundValue(1.0);
  holeFillingFilter->SetMajorityThreshold(1);
  holeFillingFilter->SetMaximumNumberOfIterations(2);

  try
  {
    holeFillingFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error filling CTA final mask holes." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputMask = holeFillingFilter->GetOutput();
  outputMask->DisconnectPipeline();

  return outputMask;
}

// Smooth final CTA vessel mask with a binary median filter
TImage::Pointer CTAProcessor::smoothFinalMask(
  TImage::Pointer inputMask
) const
{
  if (parameters.postprocessingMedianRadius == 0)
  {
    return inputMask;
  }

  typedef itk::BinaryMedianImageFilter<TImage, TImage> TMedianFilter;

  TMedianFilter::Pointer medianFilter = TMedianFilter::New();

  TImage::SizeType radius;
  radius.Fill(parameters.postprocessingMedianRadius);

  medianFilter->SetInput(inputMask);
  medianFilter->SetRadius(radius);
  medianFilter->SetForegroundValue(1.0);
  medianFilter->SetBackgroundValue(0.0);

  try
  {
    medianFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error smoothing CTA final mask." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputMask = medianFilter->GetOutput();
  outputMask->DisconnectPipeline();

  return outputMask;
}

// Complete final CTA postprocessing pipeline
TImage::Pointer CTAProcessor::postprocessVesselMask(TImage::Pointer preprocessedImage, TImage::Pointer enhancedImage, TImage::Pointer regionGrowingMask) const
{
  (void) enhancedImage;

  TImage::Pointer initialNonBoneMask =
    removeBoneFromFinalMask(preprocessedImage, regionGrowingMask);

  TImage::Pointer withoutTinyComponents =
    removeSmallFinalComponents(initialNonBoneMask);

  TImage::Pointer closedMask =
    applySoftClosing(withoutTinyComponents);

  TImage::Pointer holeFilledMask =
    fillInternalHoles(closedMask);

  TImage::Pointer secondNonBoneMask =
    removeBoneFromFinalMask(preprocessedImage, holeFilledMask);

  TImage::Pointer mainComponentMask =
    keepMainFinalComponents(secondNonBoneMask);

  TImage::Pointer finalCleanMask =
    removeSmallFinalComponents(mainComponentMask);

  return finalCleanMask;
}

// Postprocess all CTA region growing masks
void CTAProcessor::postprocessVesselMaskImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& regionGrowingMaskFolder, const std::string& finalMaskFolder)
{
  fs::create_directories(finalMaskFolder);

  std::vector<std::string> imageFiles = listImageFiles(preprocessedImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Postprocessing final CTA vessel mask for: " << imageFileName << std::endl;

    TImage::Pointer preprocessedImage = readImage(imageFileName);

    std::string enhancedImageFileName = buildEnhancedOutputFileName(imageFileName, enhancedImageFolder);

    std::string regionGrowingMaskFileName = buildRegionGrowingMaskOutputFileName(imageFileName, regionGrowingMaskFolder);

    TImage::Pointer enhancedImage = readImage(enhancedImageFileName);
    TImage::Pointer regionGrowingMask = readImage(regionGrowingMaskFileName);

    TImage::Pointer finalMask = postprocessVesselMask(preprocessedImage, enhancedImage, regionGrowingMask);

    std::string outputImageFileName = buildFinalMaskOutputFileName(imageFileName, finalMaskFolder);

    writeImage(finalMask, outputImageFileName);
  }
}

// Build output file name for final CTA postprocessed masks
std::string CTAProcessor::buildFinalMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionProcessing(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_final_mask.nii.gz");

  return outputImageFileName.string();
}

// eof - CTAPostprocessing.cpp