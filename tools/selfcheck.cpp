// Self-check for the standalone aruco_nn build (plain asserts, no opencv_ts).
#include <opencv2/aruco_nn.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace cv;
using namespace cv::aruco;
using namespace cv::aruco_nn;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::cerr << "FAIL: " << #cond << " (" << __LINE__ << ")\n";     \
        }                                                                    \
    } while (0)

static String join(const String& dir, const char* name)
{
    return dir + "/" + name;
}

static void pasteMarker(Mat& canvas, const Dictionary& dict, int id,
                        Point topLeft, int side)
{
    Mat marker;
    generateImageMarker(dict, id, side, marker, 1);
    Mat roi = canvas(Rect(topLeft.x, topLeft.y, side, side));
    cvtColor(marker, roi, COLOR_GRAY2BGR);
}

static void expectCorner(const Point2f& got, Point2f want, float tol,
                         const char* what)
{
    const float d = norm(got - want);
    if (d > tol) {
        ++failures;
        std::cerr << "FAIL: " << what << " corner error " << d << " px\n";
    }
}

int main(int argc, char** argv)
{
    String models = "models";
    for (int i = 1; i < argc; ++i)
        if (String(argv[i]) == "--models" && i + 1 < argc) models = argv[++i];

    const String det = join(models, "aruco_yunet_w32.onnx");
    const String corner = join(models, "aruco_corner_hm_int8.onnx");
    const String dec = join(models, "aruco_decoder_md64.onnx");
    auto exists = [](const String& p) {
        std::ifstream f(p.c_str(), std::ios::binary);
        return f.good();
    };
    if (!exists(det) || !exists(corner) || !exists(dec)) {
        std::cout << "SKIP: models not found under " << models << "\n";
        return 0;
    }

    const Dictionary dict4 = getPredefinedDictionary(DICT_4X4_50);
    const Dictionary dict5 = getPredefinedDictionary(DICT_5X5_50);

    // 1. two markers with the same id
    {
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4);
        Mat canvas(600, 900, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(80, 80), 140);
        pasteMarker(canvas, dict4, 7, Point(620, 330), 140);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids;
        d->detectMarkers(canvas, cs, ids);
        CHECK(ids.size() == 2);
        int iA = -1;
        for (size_t i = 0; i < cs.size(); ++i)
            if (norm(cs[i][0] - Point2f(80, 80)) < 5.f) iA = int(i);
        CHECK(iA >= 0);
        if (iA >= 0) {
            expectCorner(cs[iA][0], Point2f(80, 80), 4.f, "same-id");
            expectCorner(cs[iA][2], Point2f(219, 219), 4.f, "same-id");
        }
    }

    // 2. gray input matches color input
    {
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4);
        Mat canvas(600, 900, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(80, 80), 140);
        Mat gray;
        cvtColor(canvas, gray, COLOR_BGR2GRAY);
        std::vector<std::vector<Point2f>> c1, c2;
        std::vector<int> i1, i2;
        d->detectMarkers(canvas, c1, i1);
        d->detectMarkers(gray, c2, i2);
        CHECK(i1 == i2);
        CHECK(c1.size() == c2.size());
    }

    // 3. empty / invalid inputs
    {
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids;
        d->detectMarkers(Mat(), cs, ids);
        CHECK(ids.empty());
        bool threw = false;
        try {
            Mat bad(100, 100, CV_16UC3, Scalar::all(0));
            d->detectMarkers(bad, cs, ids);
        } catch (const cv::Exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 4. multi-dictionary indices
    {
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec,
                                                        {dict4, dict5});
        Mat canvas(600, 900, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(80, 80), 140);
        pasteMarker(canvas, dict5, 3, Point(620, 330), 140);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids, di;
        d->detectMarkersMultiDict(canvas, cs, ids, noArray(), di);
        CHECK(ids.size() == 2);
        std::map<int, int> dictOf;
        for (size_t i = 0; i < ids.size() && i < di.size(); ++i) dictOf[ids[i]] = di[i];
        CHECK(dictOf[7] == 0);
        CHECK(dictOf[3] == 1);
    }

    // 5. classicRefine corners are classic-accurate
    {
        ArucoNNParams p;
        p.classicRefine = true;
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4, p);
        Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(100, 100), 140);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids;
        d->detectMarkers(canvas, cs, ids);
        CHECK(ids.size() == 1);
        if (!cs.empty()) expectCorner(cs[0][0], Point2f(100, 100), 1.5f, "classicRefine");
    }

    // 6. neural-only path decodes the same marker
    {
        ArucoNNParams p;
        p.classicRefine = false;
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4, p);
        Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(100, 100), 140);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids;
        d->detectMarkers(canvas, cs, ids);
        CHECK(ids.size() == 1);
        if (!ids.empty()) CHECK(ids[0] == 7);
    }

    // 7. dictionary switch and parameter round-trip
    {
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4);
        Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(100, 100), 140);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids;
        d->detectMarkers(canvas, cs, ids);
        CHECK(ids.size() == 1);

        d->setDictionaries({dict5});
        CHECK(d->getDictionaries().size() == 1);
        CHECK(d->getDictionaries()[0].markerSize == 5);
        cs.clear(); ids.clear();
        d->detectMarkers(canvas, cs, ids);
        CHECK(ids.empty());

        d->setDictionaries({dict4});
        cs.clear(); ids.clear();
        d->detectMarkers(canvas, cs, ids);
        CHECK(ids.size() == 1);

        ArucoNNParams p = d->getParams();
        CHECK(p.fullImageSize == 1280);
        CHECK(p.smallFullSize == 960);
        CHECK(p.extraImageSize == 400);
        CHECK(p.tileImageSize == 0);
        CHECK(p.classicRefine);
        p.decodeDual = false;
        d->setParams(p);
        CHECK(!d->getParams().decodeDual);

        bool threw = false;
        try {
            d->setDictionaries({});
        } catch (const cv::Exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 8. confidence output
    {
        Ptr<cv::aruco_nn::ArucoDetectorYN> d = cv::aruco_nn::ArucoDetectorYN::create(det, corner, dec, dict4);
        Mat canvas(400, 600, CV_8UC3, Scalar::all(255));
        pasteMarker(canvas, dict4, 7, Point(100, 100), 140);
        std::vector<std::vector<Point2f>> cs;
        std::vector<int> ids;
        std::vector<float> conf;
        d->detectMarkersWithConfidence(canvas, cs, ids, conf);
        CHECK(ids.size() == 1);
        CHECK(conf.size() == ids.size());
        if (!conf.empty()) CHECK(conf[0] >= 0.f && conf[0] <= 1.f);
    }

    if (failures) {
        std::cerr << "FAILED: " << failures << " check(s)\n";
        return 1;
    }
    std::cout << "PASSED: all checks\n";
    return 0;
}
