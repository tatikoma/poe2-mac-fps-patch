NAME     = poe2-mac-fps-patch
CXX      = xcrun clang++
CXXFLAGS = -std=c++17 -arch arm64 -mmacosx-version-min=13.0 -O2 -Wall -Wextra -fobjc-arc
LDLIBS   = -framework Foundation -framework Metal

TownMetal.dylib: TownMetal.mm Batch.hpp Fast.hpp
	$(CXX) $(CXXFLAGS) -dynamiclib TownMetal.mm $(LDLIBS) -o $@

# Package only the files a player needs, excluding the sources.
dist: TownMetal.dylib
	rm -rf $(NAME) $(NAME).zip
	mkdir $(NAME)
	cp run.sh TownMetal.dylib independent.allow README.md LICENSE $(NAME)/
	zip -q -r -X $(NAME).zip $(NAME)
	rm -rf $(NAME)

clean:
	rm -rf TownMetal.dylib $(NAME) $(NAME).zip

.PHONY: dist clean
