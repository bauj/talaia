// Times ROOT's FindNode on the points of a .points file (tools/oracle/points.py), on one
// thread and on several, each thread with its own navigator (TGeoManager::SetMaxThreads).
//
//   source <SALOME>/env_launch.sh
//   root -l -b -q 'tools/oracle/find_node_bench.C+O("atlas.root", "atlas.points", 12, 10)'
//
// Each thread takes a contiguous share of the points and goes over it `reps` times; the
// best of three runs is printed, in µs per point (wall time / points / reps). Load is
// TGeoManager::Import, voxelisation included. Points are in mm in the file, cm for ROOT.

#include "TGeoManager.h"
#include "TGeoNavigator.h"
#include "TROOT.h"
#include "TError.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static double now()
{
   return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void run(TGeoNavigator *nav, const std::vector<double> &p, size_t lo, size_t hi, int reps, long *found)
{
   long n = 0;
   for (int r = 0; r < reps; ++r)
      for (size_t i = lo; i < hi; ++i) {
         nav->CdTop();
         if (nav->FindNode(p[3 * i], p[3 * i + 1], p[3 * i + 2]))
            ++n;
      }
   *found = n;
}

void find_node_bench(const char *geometry, const char *points, int threads = 12, int reps = 10)
{
   gErrorIgnoreLevel = kError;
   double t0 = now();
   TGeoManager::Import(geometry);
   double load = now() - t0;
   if (!gGeoManager) {
      printf("cannot read %s\n", geometry);
      return;
   }

   std::vector<double> p;
   std::ifstream in(points);
   std::string line, word;
   while (std::getline(in, line)) {
      if (line.rfind("point ", 0) != 0)
         continue;
      std::istringstream s(line);
      double x, y, z;
      s >> word >> x >> y >> z;
      p.push_back(x / 10);
      p.push_back(y / 10);
      p.push_back(z / 10);
   }
   size_t n = p.size() / 3;

   gGeoManager->SetMaxThreads(threads);
   auto timed = [&](int nt) {
      double best = 1e30;
      for (int k = 0; k < 3; ++k) {
         std::vector<long> found(nt);
         std::vector<std::thread> pool;
         double t = now();
         for (int i = 0; i < nt; ++i)
            pool.emplace_back([&, i] {
               TGeoNavigator *nav = gGeoManager->GetCurrentNavigator();
               if (!nav)
                  nav = gGeoManager->AddNavigator();
               run(nav, p, n * i / nt, n * (i + 1) / nt, reps, &found[i]);
            });
         for (auto &th : pool)
            th.join();
         // New threads next time: forget these ones' ids.
         gGeoManager->ClearThreadsMap();
         best = std::min(best, now() - t);
      }
      return 1e6 * best / (double(n) * reps);
   };
   double one = timed(1);
   double many = timed(threads);
   printf("%s: load %.2f s, %zu points x %d; FindNode µs per point: %.3f (1 thread), %.3f (%d threads)\n",
          geometry, load, n, reps, one, many, threads);
}
