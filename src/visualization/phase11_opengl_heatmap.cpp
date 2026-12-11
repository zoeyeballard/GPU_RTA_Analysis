#include <GL/gl.h>
#include <GL/glx.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <png.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kWidth = 1800;
constexpr int kHeight = 900;
constexpr std::array<int, 4> kTaskCounts{4, 8, 16, 32};

struct Cell {
    double rta_schedulable = 0.0;
    double miss_free = 0.0;
    double pooled_miss = 0.0;
    std::size_t count = 0;
};

struct Metric {
    std::string title;
    std::string unit;
    double max_value = 1.0;
};

struct Config {
    std::string input = "results/phase9_results.csv";
    std::string output = "results/figures/phase11_heatmaps_uniform.png";
    std::string model = "uniform";
};

void parse_args(int argc, char** argv, Config& config) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--input" && i + 1 < argc) {
            config.input = argv[++i];
        } else if (argument == "--output" && i + 1 < argc) {
            config.output = argv[++i];
        } else if (argument == "--model" && i + 1 < argc) {
            config.model = argv[++i];
        } else {
            throw std::invalid_argument("unknown or incomplete argument: " +
                                        argument);
        }
    }
    if (config.model != "uniform" && config.model != "lognormal" &&
        config.model != "empirical") {
        throw std::invalid_argument(
            "model must be uniform, lognormal, or empirical");
    }
}

std::vector<std::string> split_csv_row(const std::string& row) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (std::size_t i = 0; i < row.size(); ++i) {
        const char ch = row[i];
        if (ch == '"') {
            if (quoted && i + 1 < row.size() && row[i + 1] == '"') {
                field.push_back('"');
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (ch == ',' && !quoted) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(ch);
        }
    }
    if (quoted) {
        throw std::runtime_error("unterminated quoted field in Phase 9 CSV");
    }
    fields.push_back(field);
    return fields;
}

double parse_number(const std::string& value, const std::string& column) {
    if (value.empty() || value == "NA") {
        throw std::runtime_error("missing value in required column " + column);
    }
    std::size_t parsed = 0;
    const double result = std::stod(value, &parsed);
    if (parsed != value.size() || !std::isfinite(result)) {
        throw std::runtime_error("invalid numeric value in column " + column);
    }
    return result;
}

std::map<std::pair<int, int>, Cell> load_cells(const Config& config) {
    std::ifstream input(config.input);
    if (!input) {
        throw std::runtime_error("unable to open input CSV: " + config.input);
    }
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("Phase 9 CSV is empty");
    }
    const std::vector<std::string> header = split_csv_row(line);
    std::map<std::string, std::size_t> columns;
    for (std::size_t i = 0; i < header.size(); ++i) {
        columns.emplace(header[i], i);
    }
    const std::array<std::string, 6> required{
        "n_tasks", "utilization", "execution_model", "rta_sched_fraction",
        "sim_miss_free_fraction", "pooled_job_miss_probability"};
    for (const std::string& name : required) {
        if (columns.find(name) == columns.end()) {
            throw std::runtime_error("required CSV column is missing: " + name);
        }
    }

    std::map<std::pair<int, int>, Cell> cells;
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) continue;
        const std::vector<std::string> fields = split_csv_row(line);
        if (fields.size() != header.size()) {
            throw std::runtime_error("wrong field count on CSV line " +
                                     std::to_string(line_number));
        }
        if (fields[columns.at("execution_model")] != config.model) continue;

        const int tasks =
            static_cast<int>(parse_number(fields[columns.at("n_tasks")],
                                          "n_tasks"));
        const int utilization_milli = static_cast<int>(std::lround(
            parse_number(fields[columns.at("utilization")], "utilization") *
            1000.0));
        if (std::find(kTaskCounts.begin(), kTaskCounts.end(), tasks) ==
            kTaskCounts.end()) {
            throw std::runtime_error("unexpected task count in Phase 9 CSV");
        }
        Cell& cell = cells[{tasks, utilization_milli}];
        cell.rta_schedulable += parse_number(
            fields[columns.at("rta_sched_fraction")], "rta_sched_fraction");
        cell.miss_free += parse_number(
            fields[columns.at("sim_miss_free_fraction")],
            "sim_miss_free_fraction");
        cell.pooled_miss += parse_number(
            fields[columns.at("pooled_job_miss_probability")],
            "pooled_job_miss_probability");
        ++cell.count;
    }
    if (cells.empty()) {
        throw std::runtime_error("no Phase 9 rows match model " + config.model);
    }
    for (auto& entry : cells) {
        Cell& cell = entry.second;
        if (cell.count != 4) {
            throw std::runtime_error(
                "expected four period/deadline rows per heatmap cell");
        }
        cell.rta_schedulable /= cell.count;
        cell.miss_free /= cell.count;
        cell.pooled_miss /= cell.count;
    }
    return cells;
}

void color(double value, const Metric& metric) {
    double amount = std::clamp(value / metric.max_value, 0.0, 1.0);
    const std::array<std::array<float, 3>, 3> stops{{
        {{0.10f, 0.28f, 0.68f}},
        {{0.96f, 0.82f, 0.28f}},
        {{0.67f, 0.12f, 0.14f}},
    }};
    const double scaled = amount * 2.0;
    const std::size_t segment =
        std::min<std::size_t>(static_cast<std::size_t>(scaled), 1);
    const float fraction = static_cast<float>(scaled - segment);
    glColor3f(stops[segment][0] * (1.0f - fraction) +
                  stops[segment + 1][0] * fraction,
              stops[segment][1] * (1.0f - fraction) +
                  stops[segment + 1][1] * fraction,
              stops[segment][2] * (1.0f - fraction) +
                  stops[segment + 1][2] * fraction);
}

void text(int x, int y, const std::string& value, GLuint font_base) {
    glColor3f(0.10f, 0.12f, 0.16f);
    glRasterPos2i(x, y);
    glListBase(font_base);
    glCallLists(static_cast<GLsizei>(value.size()), GL_UNSIGNED_BYTE,
                value.data());
}

void rectangle(int x, int y, int width, int height) {
    glBegin(GL_QUADS);
    glVertex2i(x, y);
    glVertex2i(x + width, y);
    glVertex2i(x + width, y + height);
    glVertex2i(x, y + height);
    glEnd();
}

void draw_metric(int panel_x, const Metric& metric,
                 const std::map<std::pair<int, int>, Cell>& cells,
                 GLuint font_base) {
    constexpr int cell_width = 22;
    constexpr int cell_height = 54;
    constexpr int label_width = 44;
    constexpr int matrix_y = 380;
    const int matrix_x = panel_x + label_width;
    text(panel_x + label_width, 735, metric.title, font_base);
    text(panel_x + label_width, 708,
         "Color scale: 0 to " + std::to_string(metric.max_value) + " " +
             metric.unit,
         font_base);

    for (std::size_t row = 0; row < kTaskCounts.size(); ++row) {
        const int task_count =
            kTaskCounts[kTaskCounts.size() - 1 - row];
        const int y = matrix_y + static_cast<int>(row) * cell_height;
        text(panel_x, y + cell_height / 2 - 4,
             std::to_string(task_count), font_base);
        for (int column = 0; column < 21; ++column) {
            const int utilization_milli = 500 + column * 25;
            const Cell& cell = cells.at({task_count, utilization_milli});
            double value = 0.0;
            if (metric.title == "RTA schedulable fraction") {
                value = cell.rta_schedulable;
            } else if (metric.title == "Simulation miss-free fraction") {
                value = cell.miss_free;
            } else {
                value = cell.pooled_miss;
            }
            const int x = matrix_x + column * cell_width;
            color(value, metric);
            rectangle(x, y, cell_width - 1, cell_height - 1);
        }
    }

    for (int column = 0; column < 21; column += 4) {
        const int utilization_milli = 500 + column * 25;
        const std::string label =
            std::to_string(utilization_milli / 1000) + "." +
            (utilization_milli % 1000 < 100 ? "0" : "") +
            std::to_string(utilization_milli % 1000 / 10);
        text(matrix_x + column * cell_width - 5, matrix_y - 20, label,
             font_base);
    }
    text(matrix_x + 160, matrix_y - 52, "Utilization", font_base);
    text(panel_x, matrix_y + 4 * cell_height + 12,
         "Task count (rows)", font_base);

    const int legend_x = matrix_x;
    const int legend_y = matrix_y - 108;
    for (int i = 0; i < 180; ++i) {
        color(metric.max_value * i / 179.0, metric);
        rectangle(legend_x + i, legend_y, 1, 13);
    }
    text(legend_x, legend_y - 20, "0", font_base);
    text(legend_x + 145, legend_y - 20, std::to_string(metric.max_value),
         font_base);
}

void write_png(const std::string& path, const std::vector<unsigned char>& pixels) {
    std::filesystem::path output_path(path);
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        throw std::runtime_error("unable to create PNG: " + path);
    }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr,
                                             nullptr, nullptr);
    png_infop info = png == nullptr
                         ? nullptr
                         : png_create_info_struct(png);
    if (png == nullptr || info == nullptr) {
        if (png != nullptr) png_destroy_write_struct(&png, nullptr);
        std::fclose(file);
        throw std::runtime_error("unable to initialize PNG writer");
    }
    if (setjmp(png_jmpbuf(png)) != 0) {
        png_destroy_write_struct(&png, &info);
        std::fclose(file);
        throw std::runtime_error("PNG encoding failed: " + path);
    }
    png_init_io(png, file);
    png_set_IHDR(png, info, kWidth, kHeight, 8, PNG_COLOR_TYPE_RGBA,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
                 PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    const std::size_t stride = static_cast<std::size_t>(kWidth) * 4;
    for (int y = kHeight - 1; y >= 0; --y) {
        png_write_row(png, const_cast<png_bytep>(
                               pixels.data() + static_cast<std::size_t>(y) *
                                                   stride));
    }
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(file);
}

void render(const Config& config,
            const std::map<std::pair<int, int>, Cell>& cells) {
    Display* display = XOpenDisplay(nullptr);
    if (display == nullptr) {
        throw std::runtime_error("cannot open X11 display for GLX rendering");
    }
    const int screen = DefaultScreen(display);
    int attributes[] = {GLX_RGBA, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8,
                        GLX_BLUE_SIZE, 8, GLX_ALPHA_SIZE, 8, None};
    XVisualInfo* visual = glXChooseVisual(display, screen, attributes);
    if (visual == nullptr) {
        XCloseDisplay(display);
        throw std::runtime_error("GLX could not choose an RGBA visual");
    }
    const Colormap colormap =
        XCreateColormap(display, RootWindow(display, screen), visual->visual,
                        AllocNone);
    XSetWindowAttributes window_attributes{};
    window_attributes.colormap = colormap;
    window_attributes.event_mask = StructureNotifyMask;
    const Window window = XCreateWindow(
        display, RootWindow(display, screen), 0, 0, kWidth, kHeight, 0,
        visual->depth, InputOutput, visual->visual, CWColormap | CWEventMask,
        &window_attributes);
    XMapWindow(display, window);
    XSync(display, False);

    GLXContext context = glXCreateContext(display, visual, nullptr, True);
    if (context == nullptr || !glXMakeCurrent(display, window, context)) {
        if (context != nullptr) glXDestroyContext(display, context);
        XDestroyWindow(display, window);
        XFreeColormap(display, colormap);
        XFree(visual);
        XCloseDisplay(display);
        throw std::runtime_error("unable to create an active GLX context");
    }
    XFontStruct* font = XLoadQueryFont(display, "fixed");
    if (font == nullptr) {
        glXMakeCurrent(display, None, nullptr);
        glXDestroyContext(display, context);
        XDestroyWindow(display, window);
        XFreeColormap(display, colormap);
        XFree(visual);
        XCloseDisplay(display);
        throw std::runtime_error("unable to load X11 fixed font for labels");
    }
    const GLuint font_base = glGenLists(128);
    glXUseXFont(font->fid, 0, 128, font_base);

    glViewport(0, 0, kWidth, kHeight);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, kWidth, 0, kHeight, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glClearColor(0.97f, 0.98f, 0.99f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    text(90, 835, "GPU schedulability and miss-probability heatmaps", font_base);
    text(90, 804,
         "Execution model: " + config.model +
             " | Each cell averages four period/deadline configurations",
         font_base);

    const std::array<Metric, 3> metrics{{
        {"RTA schedulable fraction", "fraction", 1.0},
        {"Simulation miss-free fraction", "fraction", 1.0},
        {"Pooled job miss probability", "probability", 0.0},
    }};
    double max_miss = 0.0;
    for (const auto& entry : cells) {
        max_miss = std::max(max_miss, entry.second.pooled_miss);
    }
    std::array<Metric, 3> plotted = metrics;
    plotted[2].max_value = max_miss > 0.0 ? max_miss : 1.0;
    for (std::size_t panel = 0; panel < plotted.size(); ++panel) {
        draw_metric(60 + static_cast<int>(panel) * 570, plotted[panel], cells,
                    font_base);
    }

    glFlush();
    glFinish();
    glReadBuffer(GL_FRONT);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    std::vector<unsigned char> pixels(
        static_cast<std::size_t>(kWidth) * kHeight * 4);
    glReadPixels(0, 0, kWidth, kHeight, GL_RGBA, GL_UNSIGNED_BYTE,
                 pixels.data());
    write_png(config.output, pixels);

    glDeleteLists(font_base, 128);
    XFreeFont(display, font);
    glXMakeCurrent(display, None, nullptr);
    glXDestroyContext(display, context);
    XDestroyWindow(display, window);
    XFreeColormap(display, colormap);
    XFree(visual);
    XCloseDisplay(display);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Config config;
        parse_args(argc, argv, config);
        const auto cells = load_cells(config);
        render(config, cells);
        std::cout << "Wrote " << config.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "OpenGL heatmap failed: " << error.what() << '\n';
        return 1;
    }
}
