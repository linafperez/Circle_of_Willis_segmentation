#ifndef MRA_PROCESSOR_H
#define MRA_PROCESSOR_H

#include <string>
#include <vector>

#include <itkImage.h>
#include <itkSymmetricSecondRankTensor.h>

#include "MRAParameters.h"

#ifndef ANGIO_IMAGE_TYPES_DEFINED
#define ANGIO_IMAGE_TYPES_DEFINED

// Image type
const unsigned int Dimension = 3;
typedef float TPixel;
typedef itk::Image<TPixel, Dimension> TImage;

// Hessian image type
typedef itk::SymmetricSecondRankTensor<double, Dimension> THessianPixel;
typedef itk::Image<THessianPixel, Dimension> THessianImage;

#endif

class MRAProcessor
{
  private:
    MRAParameters parameters;

  public:
    MRAProcessor(const MRAParameters& parametersValue);

    void preprocessImageFolder(
      const std::string& inputImageFolder,
      const std::string& outputImageFolder
    );

    void enhanceVesselsImageFolder(
      const std::string& inputImageFolder,
      const std::string& outputImageFolder
    );

    void createVesselCandidateMaskImageFolder(
      const std::string& preprocessedImageFolder,
      const std::string& enhancedImageFolder,
      const std::string& candidateMaskFolder
    );

    void segmentVesselsByRegionGrowingImageFolder(
      const std::string& preprocessedImageFolder,
      const std::string& enhancedImageFolder,
      const std::string& candidateMaskFolder,
      const std::string& seedMaskFolder,
      const std::string& regionGrowingMaskFolder
    );

  private:
    // MRA preprocessing
    std::string buildPreprocessedOutputFileName(
      const std::string& imageFileName,
      const std::string& outputImageFolder
    ) const;

    bool endsWithPreprocessing(
      const std::string& text,
      const std::string& suffix
    ) const;

    std::string removeNiftiExtensionPreprocessing(
      const std::string& fileName
    ) const;

    double computeImagePercentile(
      TImage::Pointer inputImage,
      double percentile
    ) const;

    TImage::Pointer applyAdaptiveSigmoidWindow(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer reduceNoiseWithAdaptiveFilter(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer normalizeIntensity(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer preprocessImage(
      TImage::Pointer inputImage
    ) const;

    // MRA processing
    bool endsWithProcessing(
      const std::string& text,
      const std::string& suffix
    ) const;

    std::string removeNiftiExtensionProcessing(
      const std::string& fileName
    ) const;

    std::string buildEnhancedOutputFileName(
      const std::string& imageFileName,
      const std::string& outputImageFolder
    ) const;

    std::string buildCandidateMaskOutputFileName(
      const std::string& imageFileName,
      const std::string& outputImageFolder
    ) const;

    std::string buildSeedMaskOutputFileName(
      const std::string& imageFileName,
      const std::string& outputImageFolder
    ) const;

    std::string buildRegionGrowingMaskOutputFileName(
      const std::string& imageFileName,
      const std::string& outputImageFolder
    ) const;

    TImage::Pointer rescaleEnhancedImage(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer computeHessianVesselness(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer createIntensityCompatibilityMask(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer createOtsuHighTubularResponseMask(
      TImage::Pointer inputImage
    ) const;

    TImage::Pointer multiplyImages(
      TImage::Pointer firstImage,
      TImage::Pointer secondImage
    ) const;

    TImage::Pointer scaleImageByConstant(
      TImage::Pointer inputImage,
      double scaleValue
    ) const;

    TImage::Pointer combinePreprocessedAndVesselness(
      TImage::Pointer preprocessedImage,
      TImage::Pointer vesselnessImage
    ) const;

    TImage::Pointer createVesselCandidateMask(
      TImage::Pointer preprocessedImage,
      TImage::Pointer enhancedImage
    ) const;

    double computeMaskedPercentile(
      TImage::Pointer valueImage,
      TImage::Pointer maskImage,
      double percentile
    ) const;

    std::vector<TImage::IndexType> selectRegionGrowingSeeds(
      TImage::Pointer candidateMask,
      TImage::Pointer enhancedImage
    ) const;

    TImage::Pointer createSeedMask(
      TImage::Pointer referenceImage,
      const std::vector<TImage::IndexType>& seeds
    ) const;

    TImage::Pointer createRegionGrowingMaskFromSeeds(
      TImage::Pointer candidateMask,
      const std::vector<TImage::IndexType>& seeds
    ) const;
};

#endif
