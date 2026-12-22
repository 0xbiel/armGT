import Foundation

/// GT7 1.71's track layouts. The identifiers are the game's own course labels.
struct Track: Identifiable, Hashable {
    let id: String
    let title: String
    struct Group { let name: String; let layouts: [Track] }

    static func group(of id: String) -> Group? { groups.first { $0.layouts.contains { $0.id == id } } }
    /// "Suzuka Circuit, East Course", or just the circuit when it has one layout.
    static func name(_ id: String) -> String {
        guard let group = group(of: id), let layout = group.layouts.first(where: { $0.id == id }) else { return id }
        return group.layouts.count == 1 ? group.name : group.name + ", " + layout.title
    }
    static let all = groups.flatMap(\.layouts)
    static let groups: [Group] = table.split(separator: "\n").map { line in
        let parts = line.split(separator: "|").map(String.init)
        return Group(name: parts[0], layouts: parts.dropFirst().map {
            let pair = $0.split(separator: "=", maxSplits: 1).map(String.init)
            return Track(id: pair[0], title: pair[1])
        })
    }
    private static let table = """
        24 Heures du Mans Racing Circuit|sarthe=Full Course|sarthe_old=No Chicane
        Alsace|eifel_01=Village|r_eifel_01=Village, Reverse|eifel_01_short=Test Course|r_eifel_01_short=Test Course, Reverse
        Autodrome Lago Maggiore|permanent_02=Full Course|r_permanent_02=Full Course, Reverse|permanent_02_east=East|r_permanent_02_east=East, Reverse|permanent_02_east_short=East End|r_permanent_02_east_short=East End, Reverse|permanent_02_short=Center|r_permanent_02_short=Center, Reverse|permanent_02_west=West|r_permanent_02_west=West, Reverse|permanent_02_west_short=West End|r_permanent_02_west_short=West End, Reverse
        Autodromo Nazionale Monza|monza=Full Course|monza_no_chicane=No Chicane
        Autopolis International Racing Course|autopolis_international=International|autopolis_short=Short Course
        Autódromo de Interlagos|interlagos_GP=Full Course
        BB Raceway|oval_03=Full Course|r_oval_03=Full Course, Reverse
        Blue Moon Bay Speedway|oval_02=Full Course|r_oval_02=Full Course, Reverse|oval_02_infield_A=Infield A|r_oval_02_infield_A=Infield A, Reverse|oval_02_infield_B=Infield B|r_oval_02_infield_B=Infield B, Reverse
        Brands Hatch|brandshatch=Grand Prix Circuit|brandshatch_indy=Indy Circuit
        Circuit de Barcelona-Catalunya|catalunya_GP=Grand Prix Layout|catalunya_GP_nochicane=Grand Prix Layout, No Chicane|catalunya_national=National Layout|catalunya_rallycross=Rallycross Layout (dirt)
        Circuit de Sainte-Croix|sainte_croix_A=A|r_sainte_croix_A=A, Reverse|sainte_croix_B=B|r_sainte_croix_B=B, Reverse|sainte_croix_C=C|r_sainte_croix_C=C, Reverse
        Circuit de Spa-Francorchamps|spa=Full Course|spa_24h=24h Layout
        Circuit Gilles-Villeneuve|gilles_villeneuve=Full Course
        Colorado Springs|wilderness_03_Layout01=Lake (dirt)|r_wilderness_03_Layout01=Lake (dirt), Reverse
        Daytona International Speedway|daytona_roadcourse=Road Course|daytona_tri_oval=Tri-Oval
        Deep Forest Raceway|deepforest=Full Course|r_deepforest=Full Course, Reverse
        Dragon Trail|dragontrail_02=Gardens|r_dragontrail_02=Gardens, Reverse|permanent_01=Seaside|r_permanent_01=Seaside, Reverse
        Eiger Nordwand|eiger=Full Course|r_eiger=Full Course, Reverse
        Fishermans Ranch|wilderness_01=Full Course (dirt)|r_wilderness_01=Full Course (dirt), Reverse
        Fuji International Speedway|fuji=Full Course|fuji_gt=GT Layout
        Goodwood Motor Circuit|goodwood_circuit=Full Course
        Grand Valley|grandvalley=Highway 1|r_grandvalley=Highway 1, Reverse|grandvalley_east=South|r_grandvalley_east=South, Reverse
        High Speed Ring|highspeedring=Full Course|r_highspeedring=Full Course, Reverse
        Kyoto Driving Park|drivingPark_01=Yamagiwa|r_drivingPark_01=Yamagiwa, Reverse|drivingPark_02=Miyabi|drivingPark_04=Yamagiwa + Miyabi|r_drivingPark_04=Yamagiwa + Miyabi, Reverse
        Lake Louise|snow_track_long=Long Track (snow)|r_snow_track_long=Long Track (snow), Reverse|snow_track_short=Short Track (snow)|r_snow_track_short=Short Track (snow), Reverse|snow_track_tri_oval=Tri-Oval (snow)|r_snow_track_tri_oval=Tri-Oval (snow), Reverse
        Michelin Raceway Road Atlanta|road_atlanta=Full Course
        Mount Panorama Motor Racing Circuit|mount_panorama=Full Course
        Northern Isle Speedway|oval_01=Full Course
        Nürburgring|nurburgring_24h=24h Layout|nurburgring_GP=Grand Prix|nurburgring_endurance=Endurance|r_nurburgring_endurance=Endurance, Reverse|nurburgring_nord=Nordschleife|nurburgring_sprint=Sprint|nurburgring_tourist=Nordschleife Tourist Layout
        Red Bull Ring|redbullring=Full Course|redbullring_short=Short Track
        Sardegna – Road Track|sardegna_road_A=A|r_sardegna_road_A=A, Reverse|sardegna_road_B=B|r_sardegna_road_B=B, Reverse|sardegna_road_C=C|r_sardegna_road_C=C, Reverse
        Sardegna – Windmills|wilderness_02_Layout02=Full Course (dirt)|r_wilderness_02_Layout02=Full Course (dirt), Reverse
        Special Stage Route X|routex_oval=Full Course|routex_oval_1000=1000 m|routex_oval_400=400 m
        Suzuka Circuit|suzuka=Full Course|suzuka_east=East Course
        Tokyo Expressway|tokyo_expwy_01=Central Clockwise|tokyo_expwy_01_inner=Central Counterclockwise|tokyo_expwy_02=East Clockwise|tokyo_expwy_02_inner=East Counterclockwise|tokyo_expwy_03=South Clockwise|tokyo_expwy_03_inner=South Counterclockwise
        Trial Mountain Circuit|trialmountain=Full Course|r_trialmountain=Full Course, Reverse
        Tsukuba Circuit|tsukuba=Full Course
        Watkins Glen International|watkins_glen_long=Long Course|watkins_glen_short=Short Course
        WeatherTech Raceway Laguna Seca|laguna=Full Course
        Willow Springs International Raceway|wls_big_willow=Big Willow|wls_horse_thief_mile=Horse Thief Mile|r_wls_horse_thief_mile=Horse Thief Mile, Reverse|wls_streets=Streets of Willow Springs|r_wls_streets=Streets of Willow Springs, Reverse
        Yas Marina Circuit|yas_marina=Full Course
        """
}
