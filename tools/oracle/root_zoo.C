// A zoo of ROOT shapes and placements for the exporter and talaia-root (design.md §11).
//
// Every TGeo class of design.md §3.2, segmented where the class allows it, placed with
// asymmetric rotations; composites of each operation with matrices on both operands and
// a half-space; scaled shapes, one mirrored; a reflected node; an assembly; divisions of
// every pattern the exporter expands; MANY nodes overlapping ONLY ones, each other and at
// different depths. Run it through tools/root-export/export.py and tools/oracle/points.py.

TGeoRotation *rot(const char *name, double phi, double theta, double psi)
{
   return new TGeoRotation(name, phi, theta, psi);
}

void root_zoo()
{
   new TGeoManager("zoo", "talaia ROOT zoo");
   auto vac = new TGeoMedium("Vacuum", 1, new TGeoMaterial("Vacuum", 0, 0, 0));
   auto al = new TGeoMedium("Al", 2, new TGeoMaterial("Al", 26.98, 13, 2.7));
   auto mix = new TGeoMixture("Air", 2, 0.0012);
   mix->AddElement(14.01, 7, 0.755);
   mix->AddElement(16.00, 8, 0.245);
   auto air = new TGeoMedium("Air", 3, mix);
   auto fe = new TGeoMedium("Fe", 4, new TGeoMaterial("Fe", 55.85, 26, 7.87));

   auto top = gGeoManager->MakeBox("TOP", vac, 300, 300, 300);
   gGeoManager->SetTopVolume(top);
   int k = 0;
   // A grid of cells 120 cm apart, from (-240, -240, -240).
   auto at = [&](TGeoVolume *v, const char *rname, double a, double b, double c) {
      double x = -240 + 120 * (k % 5), y = -240 + 120 * ((k / 5) % 5), z = -240 + 120 * (k / 25);
      ++k;
      top->AddNode(v, 1, new TGeoCombiTrans(x, y, z, rot(rname, a, b, c)));
   };

   // Primitives.
   at(new TGeoVolume("box", new TGeoBBox("box", 20, 30, 40), al), "r0", 10, 20, 30);
   double org[3] = {5, -7, 3};
   at(new TGeoVolume("boxo", new TGeoBBox("boxo", 20, 15, 10, org), al), "r1", 0, 0, 0);
   at(new TGeoVolume("tube", new TGeoTube("tube", 10, 30, 35), al), "r2", 30, 40, 50);
   at(new TGeoVolume("tubs", new TGeoTubeSeg("tubs", 0, 35, 30, 20, 250), al), "r3", 15, 25, 35);
   at(new TGeoVolume("tubs2", new TGeoTubeSeg("tubs2", 12, 35, 30, -40, 80), al), "r4", 0, 90, 0);
   at(new TGeoVolume("ctub", new TGeoCtub("ctub", 8, 30, 30, 10, 300, 0, -0.3, -0.95, 0.2, 0.1, 0.97), al),
      "r5", 20, 10, 5);
   at(new TGeoVolume("cone", new TGeoCone("cone", 30, 5, 20, 10, 40), al), "r6", 40, 30, 20);
   at(new TGeoVolume("cons", new TGeoConeSeg("cons", 30, 0, 35, 8, 15, 100, 400), al), "r7", 5, 60, 5);
   at(new TGeoVolume("sph", new TGeoSphere("sph", 10, 40, 30, 120, 20, 300), al), "r8", 10, 50, 70);
   at(new TGeoVolume("sph2", new TGeoSphere("sph2", 0, 40, 0, 70, 0, 360), al), "r9", 0, 0, 0);
   at(new TGeoVolume("tor", new TGeoTorus("tor", 28, 4, 12, 30, 270), al), "r10", 25, 35, 45);
   at(new TGeoVolume("eltu", new TGeoEltu("eltu", 40, 20, 30), al), "r11", 30, 20, 10);
   at(new TGeoVolume("para", new TGeoPara("para", 20, 25, 30, 15, 20, 30), al), "r12", 10, 10, 10);
   at(new TGeoVolume("trd1", new TGeoTrd1("trd1", 10, 30, 25, 35), al), "r13", 20, 30, 40);
   at(new TGeoVolume("trd2", new TGeoTrd2("trd2", 10, 30, 35, 15, 35), al), "r14", 50, 40, 30);
   at(new TGeoVolume("trap", new TGeoTrap("trap", 30, 15, 30, 20, 10, 15, 10, 25, 15, 25, 10), al), "r15", 5, 15, 25);
   at(new TGeoVolume("gtra", new TGeoGtra("gtra", 30, 15, 30, 30, 20, 10, 15, 10, 25, 15, 25, 10), al), "r16", 0, 0, 0);
   auto arb = new TGeoArb8("arb", 30);
   double av[16] = {-30, -25, -30, 25, 30, 25, 30, -25, -20, -10, -15, 20, 25, 15, 20, -20};
   for (int i = 0; i < 8; ++i)
      arb->SetVertex(i, av[2 * i], av[2 * i + 1]);
   at(new TGeoVolume("arb", arb, al), "r17", 10, 30, 50);
   auto pcon = new TGeoPcon("pcon", 30, 250, 4);
   pcon->DefineSection(0, -35, 0, 20);
   pcon->DefineSection(1, -10, 10, 30);
   pcon->DefineSection(2, 10, 10, 15);
   pcon->DefineSection(3, 35, 0, 40);
   at(new TGeoVolume("pcon", pcon, al), "r18", 20, 40, 60);
   auto pgon = new TGeoPgon("pgon", 15, 360, 7, 3);
   pgon->DefineSection(0, -35, 5, 25);
   pgon->DefineSection(1, 0, 15, 40);
   pgon->DefineSection(2, 35, 0, 20);
   at(new TGeoVolume("pgon", pgon, al), "r19", 30, 30, 30);
   auto pgon2 = new TGeoPgon("pgon2", -20, 200, 4, 2);
   pgon2->DefineSection(0, -30, 10, 30);
   pgon2->DefineSection(1, 30, 20, 40);
   at(new TGeoVolume("pgon2", pgon2, al), "r20", 0, 45, 0);
   auto xtru = new TGeoXtru(3);
   double xx[7] = {-30, -10, 0, 10, 30, 20, -20}, xy[7] = {-20, -25, 0, -25, -20, 25, 25};
   xtru->DefinePolygon(7, xx, xy);
   xtru->DefineSection(0, -30, -5, 3, 0.8);
   xtru->DefineSection(1, 5, 2, -2, 1.1);
   xtru->DefineSection(2, 30, 0, 0, 0.6);
   at(new TGeoVolume("xtru", xtru, al), "r21", 15, 30, 45);
   at(new TGeoVolume("parab", new TGeoParaboloid("parab", 10, 35, 30), al), "r22", 10, 20, 30);
   at(new TGeoVolume("hype", new TGeoHype("hype", 10, 30, 25, 40, 30), al), "r23", 20, 40, 10);

   // Composites: each operation, matrices on both sides, a half-space.
   new TGeoBBox("cb", 30, 30, 30);
   new TGeoSphere("cs", 0, 38);
   new TGeoTube("ct", 0, 12, 50);
   double hp[3] = {0, 0, 10}, hn[3] = {0.2, 0.3, 1};
   new TGeoHalfSpace("hs", hp, hn);
   (new TGeoCombiTrans("cm1", 5, -3, 2, rot("cr1", 10, 20, 30)))->RegisterYourself();
   (new TGeoCombiTrans("cm2", -4, 6, 0, rot("cr2", 0, 90, 30)))->RegisterYourself();
   at(new TGeoVolume("comp1", new TGeoCompositeShape("comp1", "(cb:cm1 - ct:cm2) * cs"), al), "r24", 5, 10, 15);
   at(new TGeoVolume("comp2", new TGeoCompositeShape("comp2", "cs + ct:cm2 - hs"), al), "r25", 30, 60, 90);
   at(new TGeoVolume("comp3", new TGeoCompositeShape("comp3", "cb * hs:cm1"), al), "r26", 0, 0, 0);

   // Scaled shapes, one mirrored.
   at(new TGeoVolume("scl", new TGeoScaledShape("scl", new TGeoConeSeg(25, 0, 20, 5, 10, 20, 200), new TGeoScale(1.5, 0.8, 1.2)), al),
      "r27", 20, 30, 40);
   at(new TGeoVolume("sclm", new TGeoScaledShape("sclm", new TGeoTrd2(10, 25, 15, 5, 30), new TGeoScale(1, 1, -1)), al),
      "r28", 0, 30, 0);

   // A reflected node, with a daughter.
   auto rv = new TGeoVolume("refl", new TGeoTrd2("refl", 10, 30, 35, 15, 35), al);
   rv->AddNode(new TGeoVolume("refld", new TGeoBBox("refld", 5, 8, 10), fe), 1, new TGeoTranslation(4, 10, 15));
   auto rm = new TGeoHMatrix(*rot("r29", 20, 30, 40));
   rm->ReflectX(kFALSE);
   rm->SetDx(-240 + 120 * (k % 5));
   rm->SetDy(-240 + 120 * ((k / 5) % 5));
   rm->SetDz(-240 + 120 * (k / 25));
   ++k;
   top->AddNode(rv, 1, rm);

   // An assembly of two boxes and a tube, placed twice.
   auto as = new TGeoVolumeAssembly("asm");
   as->AddNode(new TGeoVolume("asb", new TGeoBBox("asb", 10, 10, 10), fe), 1, new TGeoTranslation(-15, 0, 0));
   as->AddNode(new TGeoVolume("ast", new TGeoTube("ast", 0, 8, 20), fe), 1, new TGeoCombiTrans(15, 0, 0, rot("ar", 0, 90, 0)));
   at(as, "r30", 10, 20, 30);
   at(as, "r31", 40, 50, 60);

   // Divisions: box x/y/z, tube r/phi/z, cone z/phi, pcon z/phi, pgon phi/z.
   auto dvbox = gGeoManager->MakeBox("dvbox", air, 40, 30, 20);
   dvbox->Divide("dvbx", 1, 4, -40, 20)->Divide("dvbxy", 2, 3, -30, 20);
   at(dvbox, "r32", 15, 25, 35);
   auto dvbz = gGeoManager->MakeBox("dvbz", air, 30, 30, 40);
   dvbz->Divide("dvbzz", 3, 5, 0, 0);
   at(dvbz, "r33", 0, 0, 0);
   auto dvtr = gGeoManager->MakeTube("dvtr", air, 5, 40, 30);
   dvtr->Divide("dvtrr", 1, 5, 0, 0);
   at(dvtr, "r34", 20, 30, 40);
   auto dvtp = gGeoManager->MakeTubs("dvtp", air, 10, 40, 30, 20, 290);
   dvtp->Divide("dvtpp", 2, 9, 0, 0);
   at(dvtp, "r35", 10, 50, 10);
   auto dvtz = gGeoManager->MakeTube("dvtz", air, 0, 30, 40);
   dvtz->Divide("dvtzz", 3, 4, 0, 0);
   at(dvtz, "r36", 0, 90, 0);
   auto dvcz = gGeoManager->MakeCone("dvcz", air, 35, 5, 15, 10, 40);
   dvcz->Divide("dvczz", 3, 5, 0, 0);
   at(dvcz, "r37", 30, 20, 10);
   auto dvcp = gGeoManager->MakeCons("dvcp", air, 35, 0, 30, 5, 15, 0, 360);
   dvcp->Divide("dvcpp", 2, 6, 0, 0);
   at(dvcp, "r38", 5, 10, 15);
   auto dvpc = gGeoManager->MakePcon("dvpc", air, 0, 360, 3);
   auto pc = (TGeoPcon *)dvpc->GetShape();
   pc->DefineSection(0, -35, 0, 20);
   pc->DefineSection(1, 0, 5, 35);
   pc->DefineSection(2, 35, 0, 25);
   dvpc->Divide("dvpcp", 2, 8, 0, 0);
   at(dvpc, "r39", 20, 20, 20);
   auto dvpz = gGeoManager->MakePcon("dvpz", air, 10, 300, 2);
   auto pz = (TGeoPcon *)dvpz->GetShape();
   pz->DefineSection(0, -35, 5, 20);
   pz->DefineSection(1, 35, 10, 40);
   dvpz->Divide("dvpzz", 3, 7, 0, 0);
   at(dvpz, "r40", 0, 30, 60);
   auto dvpg = gGeoManager->MakePgon("dvpg", air, 0, 360, 6, 2);
   auto pg = (TGeoPgon *)dvpg->GetShape();
   pg->DefineSection(0, -30, 5, 30);
   pg->DefineSection(1, 30, 10, 40);
   dvpg->Divide("dvpgp", 2, 6, 0, 0);
   at(dvpg, "r41", 30, 40, 50);
   auto dvgz = gGeoManager->MakePgon("dvgz", air, 30, 240, 4, 2);
   auto gz = (TGeoPgon *)dvgz->GetShape();
   gz->DefineSection(0, -30, 5, 30);
   gz->DefineSection(1, 30, 10, 40);
   dvgz->Divide("dvgzz", 3, 6, 0, 0);
   at(dvgz, "r42", 10, 30, 50);

   // MANY: in a mother, two MANY boxes overlapping each other and an ONLY tube; a MANY
   // sphere with a daughter, deeper than the boxes where they meet.
   auto mm = new TGeoVolume("many", new TGeoBBox("many", 45, 45, 45), air);
   mm->AddNodeOverlap(new TGeoVolume("mb1", new TGeoBBox("mb1", 25, 20, 30), fe), 1, new TGeoTranslation(-10, 0, 0));
   mm->AddNodeOverlap(new TGeoVolume("mb2", new TGeoBBox("mb2", 20, 25, 30), al), 1, new TGeoCombiTrans(10, 5, 0, rot("mr", 20, 0, 0)));
   mm->AddNode(new TGeoVolume("mt", new TGeoTube("mt", 0, 8, 40), fe), 1, new TGeoTranslation(0, 0, 0));
   auto msph = new TGeoVolume("ms", new TGeoSphere("ms", 0, 22), air);
   msph->AddNode(new TGeoVolume("msd", new TGeoBBox("msd", 8, 8, 8), fe), 1, new TGeoTranslation(5, 0, 0));
   mm->AddNodeOverlap(msph, 1, new TGeoTranslation(15, 15, 10));
   at(mm, "r43", 10, 20, 30);

   gGeoManager->CloseGeometry();
}
