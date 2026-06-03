#ifndef CTA_PROCESSOR_H
#define CTA_PROCESSOR_H

#include <string>
#include <vector>

#include <itkImage.h>
#include <itkSymmetricSecondRankTensor.h>

#include "CTAParameters.h"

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

class CTAProcessor
{
  private:
    CTAParameters parameters;

  public:
    CTAProcessor(const CTAParameters& parametersValue);

    // CTA preprocessing
    void preprocessImageFolder(const std::string& inputImageFolder, const std::string& outputImageFolder);

    // CTA processing
    void enhanceVesselsImageFolder(const std::string& inputImageFolder, const std::string& outputImageFolder);
    void createVesselCandidateMaskImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& candidateMaskFolder);
    void segmentVesselsByRegionGrowingImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& candidateMaskFolder, const std::string& seedMaskFolder, const std::string& regionGrowingMaskFolder);

    // CTA postprocessing
    void postprocessVesselMaskImageFolder(const std::string& preprocessedImageFolder, const std::string& enhancedImageFolder, const std::string& regionGrowingMaskFolder, const std::string& finalMaskFolder);

  private:
    // CTA preprocessing
    std::string buildPreprocessedOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const;
    bool endsWithPreprocessing(const std::string& text, const std::string& suffix) const;
    std::string removeNiftiExtensionPreprocessing(const std::string& fileName) const;
    TImage::Pointer applyFixedIntensityWindow(TImage::Pointer inputImage) const;
    TImage::Pointer reduceNoiseWithAdaptiveFilter(TImage::Pointer inputImage) const;
    TImage::Pointer normalizeIntensity(TImage::Pointer inputImage) const;
    TImage::Pointer preprocessImage(TImage::Pointer inputImage) const;

    // CTA processing
    bool endsWithProcessing(const std::string& text, const std::string& suffix) const;
    std::string removeNiftiExtensionProcessing(const std::string& fileName) const;
    std::string buildEnhancedOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const;
    std::string buildCandidateMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const;
    std::string buildSeedMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const;
    std::string buildRegionGrowingMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const;
    TImage::Pointer rescaleEnhancedImage(TImage::Pointer inputImage) const;
    TImage::Pointer computeHessianVesselness(TImage::Pointer inputImage) const;
    TImage::Pointer computeTopHatEnhancement(TImage::Pointer inputImage) const;
    TImage::Pointer createIntensityCompatibilityMask(TImage::Pointer inputImage) const;
    TImage::Pointer createNonBoneMask(TImage::Pointer inputImage) const;
    TImage::Pointer createSeedNonBoneMask(TImage::Pointer inputImage) const;
    TImage::Pointer createCoWAnatomicalSupportMask(TImage::Pointer referenceImage) const;
    TImage::Pointer createOtsuHighTubularResponseMask(TImage::Pointer inputImage) const;
    TImage::Pointer createMaskedHighTubularResponseMask(TImage::Pointer enhancedImage, TImage::Pointer supportMask) const;
    TImage::Pointer multiplyImages(TImage::Pointer firstImage, TImage::Pointer secondImage) const;
    TImage::Pointer combineEnhancedResponses(TImage::Pointer firstImage, TImage::Pointer secondImage) const;
    TImage::Pointer createVesselCandidateMask(TImage::Pointer preprocessedImage, TImage::Pointer enhancedImage) const;
    TImage::Pointer refineCandidateMask(TImage::Pointer candidateMask) const;
    bool isOnImageBorder(const TImage::IndexType& index, const TImage::RegionType& region) const;
    double computeMaskedPercentile(TImage::Pointer valueImage, TImage::Pointer maskImage, double percentile) const;
    std::vector<TImage::IndexType> selectRegionGrowingSeeds(TImage::Pointer candidateMask, TImage::Pointer enhancedImage) const;
    TImage::Pointer createSeedMask(TImage::Pointer referenceImage, const std::vector<TImage::IndexType>& seeds) const;
    TImage::Pointer createRegionGrowingMaskFromSeeds(TImage::Pointer candidateMask, const std::vector<TImage::IndexType>& seeds) const;

    // CTA postprocessing
    std::string buildFinalMaskOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const;
    TImage::Pointer removeBoneFromFinalMask(TImage::Pointer preprocessedImage, TImage::Pointer inputMask) const;
    TImage::Pointer removeSmallFinalComponents(TImage::Pointer inputMask) const;
    TImage::Pointer keepMainFinalComponents(TImage::Pointer inputMask) const;
    TImage::Pointer applySoftClosing(TImage::Pointer inputMask) const;
    TImage::Pointer applySoftOpening(TImage::Pointer inputMask) const;
    TImage::Pointer fillInternalHoles(TImage::Pointer inputMask) const;
    TImage::Pointer smoothFinalMask(TImage::Pointer inputMask) const;
    TImage::Pointer postprocessVesselMask(TImage::Pointer preprocessedImage, TImage::Pointer enhancedImage, TImage::Pointer regionGrowingMask) const;
};

#endif
