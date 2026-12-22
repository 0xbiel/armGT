#include "server_view.h"
#include <cassert>
#include <string>
#include <unistd.h>
using armgt::ServerView;
static void put(const std::string& path, const char* text) {
    FILE* f = std::fopen(path.c_str(), "w"); assert(f); std::fputs(text, f); std::fclose(f);
}
int main() {
    // A normal game never looks for a file.
    armgt::ServerViewFile normal{nullptr};
    assert(!normal.enabled() && normal.view(1) == ServerView::shown);
    const auto path = "/tmp/armgt-server-view-" + std::to_string(getpid());
    armgt::ServerViewFile server{path.c_str(), 10};
    assert(server.enabled() && server.view(100) == ServerView::noDraws);  // Hidden until told otherwise.
    put(path, "2"); assert(server.view(105) == ServerView::noDraws);      // Not read again yet.
    assert(server.view(110) == ServerView::noPicture);
    put(path, ""); assert(server.view(120) == ServerView::noPicture);     // Half-written file.
    put(path, "7"); assert(server.view(130) == ServerView::noPicture);
    put(path, "0"); assert(server.view(140) == ServerView::shown);
    server.hide(); assert(server.view(141) == ServerView::noDraws && server.view(150) == ServerView::noDraws);
    unlink(path.c_str()); assert(server.view(160) == ServerView::noDraws);
}
