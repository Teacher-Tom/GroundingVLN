#include <rtabmap/core/CameraModel.h>
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Parameters.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/core/Transform.h>
#include <rtabmap/core/util3d.h>
#include <rtabmap/utilite/ULogger.h>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;

constexpr int kServerVersion = 1;
constexpr std::uint64_t kMaxRequestBytes = 128ULL * 1024ULL * 1024ULL;
constexpr const char *kCoordinateFrame =
    "rtab_base_x_forward_y_left_z_up";

std::atomic<bool> g_running{true};
std::atomic<int> g_listen_fd{-1};

struct Session {
    std::mutex mutex;
    std::unique_ptr<rtabmap::Odometry> odometry;
    rtabmap::Transform last_pose = rtabmap::Transform::getIdentity();
    int last_frame_index = -1;
    double camera_height_m = 0.0;
    double sensor_pitch_deg = 0.0;
    int registration_strategy = 0;
    bool scan_required = false;
};

std::mutex g_sessions_mutex;
std::unordered_map<std::string, std::shared_ptr<Session>> g_sessions;
std::size_t g_max_sessions = 256;

void signal_handler(int) {
    g_running.store(false);
    const int descriptor = g_listen_fd.exchange(-1);
    if (descriptor >= 0) {
        ::close(descriptor);
    }
}

bool read_exact(int descriptor, void *destination, std::size_t size) {
    auto *output = static_cast<std::uint8_t *>(destination);
    std::size_t offset = 0;
    while (offset < size) {
        const ssize_t received = ::recv(
            descriptor,
            output + offset,
            size - offset,
            0
        );
        if (received == 0) {
            return false;
        }
        if (received < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                std::string("socket receive failed: ") + std::strerror(errno)
            );
        }
        offset += static_cast<std::size_t>(received);
    }
    return true;
}

void write_exact(int descriptor, const void *source, std::size_t size) {
    const auto *input = static_cast<const std::uint8_t *>(source);
    std::size_t offset = 0;
    while (offset < size) {
        const ssize_t written = ::send(
            descriptor,
            input + offset,
            size - offset,
            MSG_NOSIGNAL
        );
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                std::string("socket send failed: ") + std::strerror(errno)
            );
        }
        offset += static_cast<std::size_t>(written);
    }
}

std::uint64_t decode_u64_be(const std::uint8_t *bytes) {
    std::uint64_t value = 0;
    for (int index = 0; index < 8; ++index) {
        value = (value << 8U) | static_cast<std::uint64_t>(bytes[index]);
    }
    return value;
}

void encode_u64_be(std::uint64_t value, std::uint8_t *bytes) {
    for (int index = 7; index >= 0; --index) {
        bytes[index] = static_cast<std::uint8_t>(value & 0xffU);
        value >>= 8U;
    }
}

std::vector<std::uint8_t> decode_base64(const std::string &text) {
    static constexpr unsigned char kInvalid = 0xffU;
    static const std::vector<unsigned char> table = []() {
        std::vector<unsigned char> values(256, kInvalid);
        const std::string alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (std::size_t index = 0; index < alphabet.size(); ++index) {
            values[static_cast<unsigned char>(alphabet[index])] =
                static_cast<unsigned char>(index);
        }
        return values;
    }();

    std::vector<std::uint8_t> output;
    output.reserve(text.size() * 3U / 4U);
    std::uint32_t accumulator = 0;
    int bits = 0;
    for (const unsigned char character : text) {
        if (character == '=') {
            break;
        }
        const unsigned char value = table[character];
        if (value == kInvalid) {
            if (character == '\n' || character == '\r' || character == ' ') {
                continue;
            }
            throw std::invalid_argument("invalid base64 payload");
        }
        accumulator = (accumulator << 6U) | value;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            output.push_back(static_cast<std::uint8_t>(
                (accumulator >> bits) & 0xffU
            ));
        }
    }
    return output;
}

cv::Mat decode_image(const std::string &payload, int flags) {
    const std::vector<std::uint8_t> encoded = decode_base64(payload);
    if (encoded.empty()) {
        throw std::invalid_argument("empty encoded image payload");
    }
    cv::Mat image = cv::imdecode(encoded, flags);
    if (image.empty()) {
        throw std::invalid_argument("OpenCV could not decode image payload");
    }
    return image;
}

rtabmap::Transform camera_local_transform(
    double camera_height_m,
    double sensor_pitch_deg
) {
    constexpr double kPi = 3.14159265358979323846;
    const double radians = sensor_pitch_deg * kPi / 180.0;
    // Habitat uses negative X rotation for a downward-looking camera.  RTAB's
    // base frame uses x-forward/y-left/z-up, so the equivalent base-frame
    // rotation is positive around y (therefore -radians here).
    const rtabmap::Transform camera_mount(
        0.0f,
        0.0f,
        static_cast<float>(camera_height_m),
        0.0f,
        static_cast<float>(-radians),
        0.0f
    );
    return camera_mount * rtabmap::CameraModel::opticalRotation();
}

rtabmap::ParametersMap parse_parameters(const json &payload) {
    rtabmap::ParametersMap parameters;
    if (payload.is_object()) {
        for (auto iterator = payload.begin(); iterator != payload.end(); ++iterator) {
            if (!iterator.value().is_string()) {
                throw std::invalid_argument(
                    "RTAB-Map parameter values must be strings"
                );
            }
            parameters.insert({iterator.key(), iterator.value().get<std::string>()});
        }
    }
    // Navigation invariants: no commanded-motion guess, no hidden reset and
    // no planar projection.  Loop-closure graph poses are not created here.
    parameters[rtabmap::Parameters::kOdomStrategy()] = "0";
    parameters[rtabmap::Parameters::kRegForce3DoF()] = "false";
    parameters[rtabmap::Parameters::kOdomGuessMotion()] = "false";
    parameters[rtabmap::Parameters::kOdomResetCountdown()] = "0";
    parameters[rtabmap::Parameters::kRtabmapImagesAlreadyRectified()] = "true";
    return parameters;
}

json pose_json(const rtabmap::Transform &pose, int frame_index) {
    return {
        {"frame_index", frame_index},
        {"position", {pose.x(), pose.y(), pose.z()}},
        {"rotation_matrix", {
            {pose.r11(), pose.r12(), pose.r13()},
            {pose.r21(), pose.r22(), pose.r23()},
            {pose.r31(), pose.r32(), pose.r33()},
        }},
    };
}

json covariance_json(const cv::Mat &covariance) {
    if (covariance.empty() || covariance.rows != 6 || covariance.cols != 6) {
        return nullptr;
    }
    cv::Mat covariance_double;
    covariance.convertTo(covariance_double, CV_64F);
    json rows = json::array();
    for (int row = 0; row < covariance_double.rows; ++row) {
        json values = json::array();
        for (int column = 0; column < covariance_double.cols; ++column) {
            values.push_back(covariance_double.at<double>(row, column));
        }
        rows.push_back(std::move(values));
    }
    return rows;
}

std::shared_ptr<Session> find_session(const std::string &session_id) {
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    const auto iterator = g_sessions.find(session_id);
    if (iterator == g_sessions.end()) {
        throw std::invalid_argument("unknown RTAB-Map session_id");
    }
    return iterator->second;
}

bool erase_session(const std::string &session_id) {
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    return g_sessions.erase(session_id) != 0U;
}

std::shared_ptr<Session> reset_session(
    const std::string &session_id,
    const rtabmap::ParametersMap &parameters
) {
    auto session = std::make_shared<Session>();
    const auto strategy = parameters.find(rtabmap::Parameters::kRegStrategy());
    if (strategy != parameters.end()) {
        session->registration_strategy = std::stoi(strategy->second);
    }
    session->scan_required =
        session->registration_strategy == 1 ||
        session->registration_strategy == 2;
    session->odometry.reset(rtabmap::Odometry::create(parameters));
    if (!session->odometry) {
        throw std::runtime_error("RTAB-Map could not create F2M odometry");
    }
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    if (g_sessions.find(session_id) == g_sessions.end() &&
        g_sessions.size() >= g_max_sessions) {
        throw std::runtime_error("RTAB-Map session limit reached");
    }
    g_sessions[session_id] = session;
    return session;
}

json process_frame(const json &request, bool reset) {
    const std::string session_id = request.at("session_id").get<std::string>();
    const int frame_index = request.at("frame_index").get<int>();
    const int width = request.at("width").get<int>();
    const int height = request.at("height").get<int>();
    const double stamp = request.at("timestamp_s").get<double>();
    if (session_id.empty() || width <= 0 || height <= 0 || frame_index < 0) {
        throw std::invalid_argument("invalid RTAB-Map frame metadata");
    }

    cv::Mat rgb = decode_image(request.at("rgb_jpeg").get<std::string>(), cv::IMREAD_COLOR);
    cv::Mat depth = decode_image(
        request.at("depth_mm_png").get<std::string>(),
        cv::IMREAD_UNCHANGED
    );
    if (rgb.size() != cv::Size(width, height) || rgb.type() != CV_8UC3) {
        throw std::invalid_argument("decoded RGB dimensions/type are invalid");
    }
    if (depth.size() != cv::Size(width, height) || depth.type() != CV_16UC1) {
        throw std::invalid_argument("decoded depth dimensions/type are invalid");
    }

    const json intrinsic = request.at("intrinsic");
    if (!intrinsic.is_array() || intrinsic.size() != 3) {
        throw std::invalid_argument("intrinsic must be a 3x3 array");
    }
    const double fx = intrinsic.at(0).at(0).get<double>();
    const double fy = intrinsic.at(1).at(1).get<double>();
    const double cx = intrinsic.at(0).at(2).get<double>();
    const double cy = intrinsic.at(1).at(2).get<double>();

    std::shared_ptr<Session> session;
    double camera_height_m = 0.0;
    double sensor_pitch_deg = 0.0;
    if (reset) {
        camera_height_m = request.at("camera_height_m").get<double>();
        sensor_pitch_deg = request.at("sensor_pitch_deg").get<double>();
        if (!std::isfinite(camera_height_m) || camera_height_m <= 0.0 ||
            !std::isfinite(sensor_pitch_deg)) {
            throw std::invalid_argument("invalid camera extrinsic");
        }
        session = reset_session(
            session_id,
            parse_parameters(request.value("parameters", json::object()))
        );
    } else {
        session = find_session(session_id);
    }

    std::lock_guard<std::mutex> guard(session->mutex);
    if (!reset && frame_index != session->last_frame_index + 1) {
        throw std::invalid_argument(
            "non-monotonic RTAB-Map frame index: expected " +
            std::to_string(session->last_frame_index + 1) + " got " +
            std::to_string(frame_index)
        );
    }

    // The reset request carries the fixed camera-to-agent transform.  For
    // later frames CameraModel must remain identical, so retain it in static
    // frame-local values encoded in the SensorData.  The first model is also
    // retained by F2M internally.  Later local transforms are reconstructed
    // from the session's first model via zero defaults only if needed; to keep
    // exact semantics, store the values on Session below.
    if (!reset) {
        // camera extrinsics are attached to Session in the fields below.
        camera_height_m = session->camera_height_m;
        sensor_pitch_deg = session->sensor_pitch_deg;
    } else {
        session->camera_height_m = camera_height_m;
        session->sensor_pitch_deg = sensor_pitch_deg;
    }
    const rtabmap::CameraModel model(
        fx,
        fy,
        cx,
        cy,
        camera_local_transform(camera_height_m, sensor_pitch_deg),
        0.0,
        cv::Size(width, height)
    );
    rtabmap::SensorData data(rgb, depth, model, frame_index + 1, stamp);
    int scan_points = 0;
    if (session->scan_required) {
        // Reg/Strategy=1 (ICP) and =2 (visual followed by ICP) require an
        // explicit scan.  SensorData does not implicitly turn an RGB-D image
        // into one.  Keep points in optical coordinates and attach the known
        // camera-to-base transform so RTAB-Map can apply it consistently.
        constexpr int kDepthScanDecimation = 8;
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = rtabmap::util3d::cloudFromDepth(
            depth,
            model,
            kDepthScanDecimation
        );
        rtabmap::LaserScan scan = rtabmap::util3d::laserScanFromPointCloud(
            *cloud,
            rtabmap::Transform(),
            true
        );
        scan.setLocalTransform(model.localTransform());
        scan_points = scan.size();
        data.setLaserScan(scan, false);
    }
    rtabmap::OdometryInfo info;
    const auto start = std::chrono::steady_clock::now();
    const rtabmap::Transform estimated_pose = session->odometry->process(data, &info);
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
    const bool tracked = !estimated_pose.isNull();
    if (tracked) {
        session->last_pose = estimated_pose;
    }
    session->last_frame_index = frame_index;

    const rtabmap::Transform output_pose = session->last_pose;
    return {
        {"ok", true},
        {"server_version", kServerVersion},
        {"session_id", session_id},
        {"tracked", tracked},
        {"coordinate_frame", kCoordinateFrame},
        {"pose", pose_json(output_pose, frame_index)},
        {"diagnostics", {
            {"odometry_type", static_cast<int>(session->odometry->getType())},
            {"registration_strategy", session->registration_strategy},
            {"scan_points", scan_points},
            {"lost", info.lost},
            {"features", info.features},
            {"matches", info.reg.matches},
            {"inliers", info.reg.inliers},
            {"inliers_ratio", info.reg.inliersRatio},
            {"variance", info.reg.variance},
            {"rejected_message", info.reg.rejectedMsg},
            {"local_map_size", info.localMapSize},
            {"local_keyframes", info.localKeyFrames},
            {"keyframe_added", info.keyFrameAdded},
            {"icp_inliers_ratio", info.reg.icpInliersRatio},
            {"icp_rms", info.reg.icpRMS},
            {"processing_ms", elapsed},
            {"covariance", covariance_json(info.reg.covariance)},
        }},
    };
}

json handle_request(const json &request) {
    const std::string operation = request.at("op").get<std::string>();
    if (operation == "ping") {
        std::lock_guard<std::mutex> guard(g_sessions_mutex);
        return {
            {"ok", true},
            {"server_version", kServerVersion},
            {"backend", "rtabmap_f2m_rgbd_odometry"},
            {"active_sessions", g_sessions.size()},
            {"max_sessions", g_max_sessions},
        };
    }
    if (operation == "reset") {
        return process_frame(request, true);
    }
    if (operation == "frame") {
        return process_frame(request, false);
    }
    if (operation == "close") {
        const std::string session_id = request.at("session_id").get<std::string>();
        return {{"ok", true}, {"closed", erase_session(session_id)}};
    }
    throw std::invalid_argument("unsupported RTAB-Map operation: " + operation);
}

void send_json(int descriptor, const json &response) {
    const std::string encoded = response.dump();
    std::uint8_t header[8];
    encode_u64_be(static_cast<std::uint64_t>(encoded.size()), header);
    write_exact(descriptor, header, sizeof(header));
    write_exact(descriptor, encoded.data(), encoded.size());
}

void serve_client(int descriptor) {
    std::unordered_set<std::string> connection_sessions;
    try {
        while (g_running.load()) {
            std::uint8_t header[8];
            if (!read_exact(descriptor, header, sizeof(header))) {
                break;
            }
            const std::uint64_t size = decode_u64_be(header);
            if (size == 0U || size > kMaxRequestBytes) {
                throw std::invalid_argument("invalid RTAB-Map request size");
            }
            std::string payload(static_cast<std::size_t>(size), '\0');
            if (!read_exact(descriptor, payload.data(), payload.size())) {
                break;
            }
            json request;
            std::string operation;
            std::string session_id;
            try {
                request = json::parse(payload);
                operation = request.at("op").get<std::string>();
                if (operation == "reset" || operation == "frame" ||
                    operation == "close") {
                    session_id = request.at("session_id").get<std::string>();
                }
                send_json(descriptor, handle_request(request));
                if (operation == "reset" || operation == "frame") {
                    connection_sessions.insert(session_id);
                } else if (operation == "close") {
                    connection_sessions.erase(session_id);
                }
            } catch (const std::exception &error) {
                // A reset is atomic from the client's perspective.  Do not
                // retain a half-initialized odometry object if decoding or
                // first-frame processing failed after session creation.
                if (operation == "reset" && !session_id.empty()) {
                    erase_session(session_id);
                    connection_sessions.erase(session_id);
                }
                send_json(descriptor, {
                    {"ok", false},
                    {"error", error.what()},
                    {"server_version", kServerVersion},
                });
            }
        }
    } catch (const std::exception &error) {
        std::cerr << "RTAB-Map client connection failed: " << error.what() << '\n';
    }
    for (const std::string &session_id : connection_sessions) {
        erase_session(session_id);
    }
    ::close(descriptor);
}

struct ServerOptions {
    std::string bind_address = "127.0.0.1";
    int port = 18993;
    std::size_t max_sessions = 256;
};

ServerOptions parse_options(int argc, char **argv) {
    ServerOptions options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument(argv[index]);
        auto next_value = [&]() -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            return argv[++index];
        };
        if (argument == "--bind") {
            options.bind_address = next_value();
        } else if (argument == "--port") {
            options.port = std::stoi(next_value());
        } else if (argument == "--max-sessions") {
            options.max_sessions = static_cast<std::size_t>(std::stoul(next_value()));
        } else if (argument == "--help") {
            std::cout
                << "Usage: rtabmap_rgbd_server [--bind 127.0.0.1] "
                << "[--port 18993] [--max-sessions 256]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + argument);
        }
    }
    if (options.port <= 0 || options.port > 65535 || options.max_sessions == 0U) {
        throw std::invalid_argument("invalid server port/session limit");
    }
    return options;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const ServerOptions options = parse_options(argc, argv);
        g_max_sessions = options.max_sessions;
        ULogger::setLevel(ULogger::kWarning);
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);

        const int descriptor = ::socket(AF_INET, SOCK_STREAM, 0);
        if (descriptor < 0) {
            throw std::runtime_error("could not create server socket");
        }
        g_listen_fd.store(descriptor);
        int reuse = 1;
        ::setsockopt(descriptor, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(static_cast<std::uint16_t>(options.port));
        if (::inet_pton(AF_INET, options.bind_address.c_str(), &address.sin_addr) != 1) {
            throw std::invalid_argument("--bind must be an IPv4 address");
        }
        if (::bind(descriptor, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0) {
            throw std::runtime_error(
                std::string("could not bind server socket: ") + std::strerror(errno)
            );
        }
        if (::listen(descriptor, 256) < 0) {
            throw std::runtime_error("could not listen on server socket");
        }
        std::cout
            << "RTAB-Map RGB-D server v" << kServerVersion << " listening on "
            << options.bind_address << ':' << options.port << std::endl;

        while (g_running.load()) {
            const int client = ::accept(descriptor, nullptr, nullptr);
            if (client < 0) {
                if (!g_running.load() || errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(
                    std::string("accept failed: ") + std::strerror(errno)
                );
            }
            std::thread(serve_client, client).detach();
        }
        const int open_descriptor = g_listen_fd.exchange(-1);
        if (open_descriptor >= 0) {
            ::close(open_descriptor);
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "RTAB-Map RGB-D server error: " << error.what() << '\n';
        return 1;
    }
}
